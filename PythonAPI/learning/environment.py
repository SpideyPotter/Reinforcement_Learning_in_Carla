"""One synchronous CARLA owner, shared by demonstration collection and learning."""
import queue
import logging
import random
import time

import carla
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .benchmark import location, to_transform
from .core import COMMANDS, Config, DT, EpisodeRules, RouteTracker, crosses_stop_line, digest, read_manifest

from .signal_timing import signal_phase

LOG = logging.getLogger(__name__)


class InvalidAttempt(RuntimeError):
    """Infrastructure failure: retry the same scenario, never score it as failure."""


def observation_space(config=None):
    c = config or Config()
    return spaces.Dict(image=spaces.Box(0, 255, (6, c.height, c.width), np.uint8),
                       state=spaces.Box(0, 1, (1 + len(COMMANDS),), np.float32))


class DrivingEnv(gym.Env):
    metadata = {'render_modes': ['rgb_array'], 'render_fps': 10}

    def __init__(self, manifest, host='127.0.0.1', port=2000, tm_port=8000, pool='train', render_view=False):
        self.manifest = read_manifest(manifest)
        self.config = Config(**self.manifest['config'])
        self.observation_space = observation_space(self.config)
        self.action_space = spaces.Box(-1, 1, (2,), np.float32)
        self.pool = [s for s in self.manifest['scenarios'] if s['split'] == pool]
        if not self.pool:
            raise ValueError(f'Empty scenario pool: {pool}')
        self.client = carla.Client(host, port)
        self.client.set_timeout(30)
        LOG.info('Connecting to CARLA and loading benchmark map')
        self.tm_port = tm_port
        self.world = self.client.get_world()
        if self.world.get_map().name.split('/')[-1] != self.config.town:
            self.world = self.client.load_world(self.config.town)
        if digest(self.world.get_map().to_opendrive()) != self.manifest['map_sha256']:
            raise ValueError('Map differs from frozen manifest')
        self.original_settings = self.world.get_settings()
        self.original_weather = self.world.get_weather()
        self.actors, self.sensors = [], []
        self.npcs = []
        self.light_original = []
        self.closed = False
        self.ego = None
        self.latest_rgb = None
        self.tm = self.client.get_trafficmanager(tm_port)
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = self.config.physics_dt
        settings.no_rendering_mode = self.config.observation_mode == 'state' and not render_view
        self.world.apply_settings(settings)
        LOG.info('Synchronous world configured')
        self.tm.set_synchronous_mode(True)
        self.world.set_weather(getattr(carla.WeatherParameters, self.config.weather))
        self.lights = sorted(self.world.get_actors().filter('traffic.traffic_light'),
                             key=lambda x: x.get_opendrive_id())
        self.light_lookup = {x.get_opendrive_id(): x for x in self.lights}
        self.groups = []
        seen = set()
        for light in self.lights:
            self.light_original.append((light, light.get_state(), light.is_frozen()))
            light.freeze(True)
            if light.id not in seen:
                group = sorted(light.get_group_traffic_lights(), key=lambda x: x.get_opendrive_id())
                self.groups.append(group or [light])
                seen.update(x.id for x in (group or [light]))

    def _cleanup_episode(self):
        LOG.info('Cleaning up %d owned actors', len(self.actors))
        for sensor in self.sensors:
            if sensor.is_alive:
                sensor.stop()
        for actor in reversed(self.actors):
            if actor.is_alive:
                actor.destroy()
        self.sensors.clear()
        self.actors.clear()
        self.npcs.clear()
        self.ego = None

    def _lights_at(self, seconds):
        # One arm green per junction; frozen schedule is independent of wall time.
        for group in self.groups:
            for i, light in enumerate(group):
                state, _ = signal_phase(seconds, self.scenario['light_offset_s'], i, len(group),
                                        self.scenario['kind'] == 'red_light')
                light.set_state({'green': carla.TrafficLightState.Green,
                                 'yellow': carla.TrafficLightState.Yellow,
                                 'red': carla.TrafficLightState.Red}[state])

    def _image(self, frame):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            try:
                image = self.images.get(timeout=max(.01, deadline - time.monotonic()))
            except queue.Empty as exc:
                raise InvalidAttempt(f'Camera timeout at frame {frame}') from exc
            if image.frame == frame:
                rgb = np.frombuffer(image.raw_data, np.uint8).reshape(image.height, image.width, 4)[:, :, :3][:, :, ::-1].copy()
                self.latest_rgb = rgb
                return rgb.transpose(2, 0, 1)
            if image.frame > frame:
                raise InvalidAttempt(f'Camera skipped frame {frame}')
        raise InvalidAttempt('Camera timeout')

    def _spawn_vehicle(self, bp, pose):
        actor = self.world.try_spawn_actor(bp, pose)
        if actor:
            self.actors.append(actor)
        return actor

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._cleanup_episode()
        self.scenario = dict((options or {}).get('scenario') or self.pool[int(self.np_random.integers(len(self.pool)))])
        LOG.info('Resetting scenario %s', self.scenario['id'])
        rng = random.Random(self.scenario['seed'])
        self.tm.set_random_device_seed(self.scenario['seed'])
        self.tracker = RouteTracker([r['position'] for r in self.manifest['route']])
        self.rules = EpisodeRules(self.config.max_seconds)
        self.done = False
        self.images, self.collision_events = queue.Queue(), queue.Queue()
        self.passed_lines, self.encounters = set(), set()
        self.tick_number = 0
        self.collision_seen = False
        try:
            library = self.world.get_blueprint_library()
            bp = library.find(self.config.vehicle)
            bp.set_attribute('role_name', 'learning_ego')
            self.ego = self._spawn_vehicle(bp, to_transform(self.manifest['start']))
            if self.ego is None:
                raise InvalidAttempt('Ego spawn occupied')
            self.ego.apply_control(carla.VehicleControl(brake=1))
            LOG.info('Ego spawned; attaching sensors')
            camera = library.find('sensor.camera.rgb')
            for name, value in [('image_size_x', self.config.width), ('image_size_y', self.config.height),
                                ('fov', self.config.fov), ('sensor_tick', 0.0)]:
                camera.set_attribute(name, str(value))
            actor = self.world.spawn_actor(camera, carla.Transform(carla.Location(x=1.5, z=1.65)), attach_to=self.ego)
            self.actors.append(actor)
            self.sensors.append(actor)
            actor.listen(self.images.put)
            collision = self.world.spawn_actor(library.find('sensor.other.collision'), carla.Transform(), attach_to=self.ego)
            self.actors.append(collision)
            self.sensors.append(collision)
            collision.listen(self.collision_events.put)
            # GPU sensors can miss their creation tick. Prime the pipeline before
            # requiring an exact frame; no demonstration transitions exist yet.
            for _ in range(3):
                self._lights_at(0)
                self.world.tick()
            # Settle suspension before traffic and episode time begin.
            for _ in range(10):
                self._lights_at(0)
                frame = self.world.tick()
                image = self._image(frame)
            LOG.info('Camera delivered settling frames; spawning traffic')
            while not self.collision_events.empty():
                self.collision_events.get_nowait()
            npc_bp = library.find('vehicle.tesla.model3')
            npc_bp.set_attribute('role_name', 'learning_npc')
            lead_index = int(np.searchsorted(self.tracker.cumulative, 25))
            lead_point = self.manifest['route'][lead_index]
            xyz = lead_point['position']
            lead = self._spawn_vehicle(npc_bp, carla.Transform(carla.Location(x=xyz[0], y=xyz[1], z=xyz[2] + .5),
                                                               carla.Rotation(yaw=lead_point['yaw'])))
            if lead is None:
                raise InvalidAttempt('Lead vehicle spawn failed')
            self.npcs.append(lead)
            points = self.world.get_map().get_spawn_points()
            rng.shuffle(points)
            for pose in points:
                if len(self.npcs) == self.config.npc_count:
                    break
                if pose.location.distance(self.ego.get_location()) < 20:
                    continue
                npc = self._spawn_vehicle(npc_bp, pose)
                if npc:
                    self.npcs.append(npc)
            if len(self.npcs) != self.config.npc_count:
                raise InvalidAttempt('Could not spawn exactly eight NPCs')
            for npc in self.npcs:
                npc.set_autopilot(True, self.tm_port)
                self.tm.auto_lane_change(npc, False)
                self.tm.ignore_lights_percentage(npc, 0)
                self.tm.distance_to_leading_vehicle(npc, 3)
                self.tm.set_desired_speed(npc, self.scenario['lead_kmh'] if npc.id == lead.id else 20)
            self.tm.set_path(lead, [carla.Location(*r['position']) for r in self.manifest['route'][lead_index + 1:]])
            LOG.info('Traffic configured; reading first observation')
            # First observation includes traffic; frame stack never crosses reset.
            self._lights_at(0)
            frame = self.world.tick()
            image = self._image(frame)
            self.previous_image = image.copy()
            self.previous_position = np.array(location(self.ego.get_location()))
            self.previous_front = self._front()
            self.frame = frame
            self.last_info = {}
            LOG.info('Reset complete at frame %d', frame)
            return self._observation(image), dict(scenario=self.scenario, frame=frame)
        except (RuntimeError, queue.Empty) as exc:
            self._cleanup_episode()
            raise InvalidAttempt(str(exc)) from exc

    def _front(self):
        pose = self.ego.get_transform()
        extent = self.ego.bounding_box.extent.x
        return np.array(location(pose.transform(carla.Location(x=extent))))

    def _observation(self, image):
        route = self.manifest['route']
        command = 'LANEFOLLOW'
        for r in route[self.tracker.index:self.tracker.index + 25]:
            if r['command'] in ('LEFT', 'RIGHT', 'STRAIGHT'):
                command = r['command']
                break
        state = np.zeros(1 + len(COMMANDS), np.float32)
        state[0] = min(1, self.ego.get_velocity().length() / 15.0)
        state[1 + COMMANDS.index(command)] = 1
        obs = dict(image=np.concatenate([self.previous_image, image]), state=state)
        self.previous_image = image.copy()
        return obs

    def step(self, action):
        if self.done:
            raise RuntimeError('reset() required after episode end')
        action = np.asarray(action, dtype=np.float32)
        direct_actuators = self.manifest.get('action_mode') == 'steer_throttle_brake'
        expected_actions = 3 if direct_actuators or self.manifest.get('action_mode') == 'steer_pedals_gear' else 2
        if action.shape != (expected_actions,) or not np.isfinite(action).all():
            raise ValueError('Action must be two finite numbers')
        values = np.clip(action, -1, 1).tolist()
        steer, longitudinal = values[:2]
        if direct_actuators:
            throttle, brake = float(np.clip(action[1], 0, 1)), float(np.clip(action[2], 0, 1))
            longitudinal = throttle - brake
        else:
            throttle, brake = max(0, longitudinal), max(0, -longitudinal)
        reverse = getattr(self, 'reverse', False)
        if not direct_actuators and expected_actions == 3 and self.ego.get_velocity().length() < .28:
            reverse = values[2] < 0
        self.reverse = reverse
        self.ego.apply_control(carla.VehicleControl(steer=steer, throttle=throttle,
            brake=brake, reverse=reverse, gear=-1 if reverse else 1))
        violation = False
        collision = False
        try:
            for _ in range(self.config.action_ticks):
                self._lights_at(self.tick_number * self.config.physics_dt)
                before_states = {key: light.get_state() for key, light in self.light_lookup.items()}
                self.frame = self.world.tick()
                image = self._image(self.frame)
                self.tick_number += 1
                front = self._front()
                for i, line in enumerate(self.manifest['stop_lines']):
                    center, forward = np.asarray(line['center']), np.asarray(line['forward'])
                    relative = front - center
                    along = float(relative[:2] @ forward[:2])
                    lateral = abs(float(relative[0] * -forward[1] + relative[1] * forward[0]))
                    if -20 <= along <= 0 and lateral < line['half_width']:
                        self.encounters.add(i)
                    if crosses_stop_line(self.previous_front, front, center, forward, line['half_width']):
                        self.passed_lines.add(i)
                        self.encounters.add(i)
                        violation |= before_states[line['light_id']] == carla.TrafficLightState.Red
                self.previous_front = front
                while not self.collision_events.empty():
                    self.collision_events.get_nowait()
                    collision = True
            pose = self.ego.get_transform()
            position = np.array(location(pose.location))
            speed = self.ego.get_velocity().length()
            current_route = self.manifest['route'][self.tracker.index]
            minimum_index = 0
            stage = self.manifest.get('reverse_stage')
            if stage:
                heading_error = abs((pose.rotation.yaw - stage['yaw'] + 180) % 360 - 180)
                if np.linalg.norm(position[:2] - np.array(stage['center'][:2])) <= .75 and heading_error <= 15 and speed < .28:
                    self.reverse_stage_reached = True
                if self.reverse_stage_reached:
                    minimum_index = stage['route_index']
                    delta = position - self.previous_position
                    f = pose.get_forward_vector()
                    if self.reverse and delta @ np.array([f.x, f.y, f.z]) < -.001:
                        self.reverse_distance_m += min(float(np.linalg.norm(delta)), speed * DT + .2)
            route = self.tracker.update(position, speed, current_route['lane_width'] / 2, minimum_index)
            if self.manifest.get('allowed_parking_area'):
                from .activities import parking_area_contains
                extent = self.ego.bounding_box.extent
                if parking_area_contains(position, pose.rotation.yaw, (extent.x, extent.y), self.manifest['allowed_parking_area']):
                    route['inside'] = True
            blocked = False
            forward = np.array(location(pose.get_forward_vector()))
            for npc in self.npcs:
                delta = np.array(location(npc.get_location())) - position
                ahead = float(delta @ forward)
                side = abs(delta[0] * -forward[1] + delta[1] * forward[0])
                if 0 < ahead < 12 and side < 2.2 and npc.get_velocity().length() < 2:
                    blocked = True
            for line in self.manifest['stop_lines']:
                delta = np.asarray(line['center']) - self.previous_front
                f = np.asarray(line['forward'])
                along = float(delta[:2] @ f[:2])
                side = abs(delta[0] * -f[1] + delta[1] * f[0])
                if 0 <= along <= 15 and side < line['half_width'] and self.light_lookup[line['light_id']].get_state() == carla.TrafficLightState.Red:
                    blocked = True
            state = dict(**route, speed_mps=float(speed), speed_cap_mps=min(self.config.speed_cap_kmh, self.ego.get_speed_limit()) / 3.6,
                         goal_distance_m=float(np.linalg.norm(position - np.asarray(self.manifest['route'][-1]['position']))),
                         collision=bool(collision), red_violation=bool(violation), blocked=blocked)
            if 'parking_goal' in self.manifest:
                from .parking import parking_valid
                goal = self.manifest['parking_goal']
                extent = self.ego.bounding_box.extent
                state.update(parking_valid=parking_valid(position, pose.rotation.yaw, (extent.x, extent.y), goal),
                             required_completion=.95, goal_tolerance_m=2., arrival_speed_mps=.15, arrival_hold_s=2.)
            elif self.manifest.get('destination_kind') == 'road_stop':
                state.update(required_completion=.95, goal_tolerance_m=2., arrival_speed_mps=.15, arrival_hold_s=2.)
            if stage:
                state.update(reverse_stage_reached=bool(self.reverse_stage_reached), reverse_distance_m=float(self.reverse_distance_m))
                state['parking_valid'] = bool(state['parking_valid'] and self.reverse_stage_reached
                                             and self.reverse_distance_m >= stage['required_reverse_m'])
            reward, terminated, truncated, outcome = self.rules.step(state, steer)
            info = dict(**state, outcome=outcome, elapsed_s=self.rules.elapsed, frame=self.frame,
                        position=position.tolist(), yaw=float(pose.rotation.yaw),
                        scenario_id=self.scenario['id'], seed=self.scenario['seed'], steer=steer,
                        longitudinal=longitudinal, reverse=bool(reverse), gear=-1 if reverse else 1, distance_m=float(np.linalg.norm(position - self.previous_position)),
                        throttle=throttle, brake=brake,
                        junction=self.manifest['route'][route['index']]['junction'],
                        signal_encounters=len(self.encounters), reward=reward)
            self.previous_position = position
            self.done = terminated or truncated
            self.last_info = info
            return self._observation(image), reward, terminated, truncated, info
        except (RuntimeError, queue.Empty) as exc:
            raise InvalidAttempt(str(exc)) from exc

    def render(self):
        return self.latest_rgb

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.client.set_timeout(2)
        try:
            self.client.get_server_version()
        except RuntimeError:
            LOG.error('Server unavailable; cannot restore its world. Restart CARLA before resuming.')
            return
        try:
            self._cleanup_episode()
        finally:
            for light, state, frozen in self.light_original:
                if light.is_alive:
                    light.set_state(state)
                    light.freeze(frozen)
            self.tm.set_synchronous_mode(False)
            self.world.set_weather(self.original_weather)
            self.world.apply_settings(self.original_settings)
