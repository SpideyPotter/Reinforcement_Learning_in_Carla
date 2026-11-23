"""Lightweight privileged-state driving, sharing action/termination/metric rules."""
import copy
import math
import queue
import random

import carla
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .benchmark import location, to_transform
from .core import DT, EpisodeRules, RouteTracker, action_from_pedals
from .environment import DrivingEnv, InvalidAttempt

FEATURES = ['speed/15', 'speed_cap/15', 'goal_distance/100', 'remaining_route/500',
            'lane_offset/4', 'heading_sin', 'heading_cos']
for distance in (5, 10, 20, 30, 45):
    FEATURES += [f'route_{distance}m_forward/50', f'route_{distance}m_right/50']
FEATURES += ['lead_gap/50', 'lead_closing_speed/15', 'lead_present',
             'light_distance/50', 'light_red', 'light_yellow', 'light_green', 'light_unknown',
             'previous_steer', 'previous_longitudinal']


def state_space(features=None):
    return spaces.Box(-1, 1, (len(features or FEATURES),), dtype=np.float32)


def ego_coordinates(delta, yaw):
    angle = math.radians(yaw)
    c, s = math.cos(angle), math.sin(angle)
    return float(delta[0] * c + delta[1] * s), float(-delta[0] * s + delta[1] * c)


class StateDrivingEnv(DrivingEnv):
    def __init__(self, manifest, host='127.0.0.1', port=2000, tm_port=8000, pool='train', render_view=False):
        super().__init__(manifest, host, port, tm_port, pool, render_view=render_view)
        if self.config.observation_mode != 'state':
            self.close()
            raise ValueError('StateDrivingEnv requires a state benchmark manifest')
        self.benchmark = copy.deepcopy(self.manifest)
        self.features = self.benchmark.get('features', FEATURES)
        self.observation_space = state_space(self.features)
        if self.benchmark.get('action_mode') == 'steer_pedals_gear':
            self.action_space = spaces.Box(-1, 1, (3,), dtype=np.float32)
        self.previous_action = np.zeros(2, np.float32)

    def _image(self, frame):
        # No RGB sensor or image wait: state observations are read after world.tick.
        return None

    def reset(self, *, seed=None, options=None):
        # Skip DrivingEnv.reset, which intentionally retains the camera workflow.
        gym.Env.reset(self, seed=seed)
        self._cleanup_episode()
        self.scenario = dict((options or {}).get('scenario') or self.pool[int(self.np_random.integers(len(self.pool)))])
        route = next(r for r in self.benchmark['routes'] if r['id'] == self.scenario['route_id'])
        self.manifest = dict(self.benchmark, **{k: v for k, v in route.items() if k not in ('id', 'split')})
        self.tm.set_random_device_seed(self.scenario['seed'])
        self.tracker = RouteTracker([r['position'] for r in self.manifest['route']])
        self.rules = EpisodeRules(self.config.max_seconds)
        self.done = False
        self.collision_events = queue.Queue()
        self.passed_lines, self.encounters = set(), set()
        self.tick_number = 0
        self.reverse = False
        self.reverse_stage_reached = False
        self.reverse_distance_m = 0.
        self.previous_action[:] = 0
        self.previous_speed = 0.0
        self.filtered_acceleration = 0.0
        try:
            library = self.world.get_blueprint_library()
            bp = library.find(self.config.vehicle)
            bp.set_attribute('role_name', 'state_learning_ego')
            self.ego = self._spawn_vehicle(bp, to_transform(self.manifest['start']))
            if self.ego is None:
                raise InvalidAttempt('Ego spawn is occupied')
            self.ego.apply_control(carla.VehicleControl(brake=1))
            sensor = self.world.spawn_actor(library.find('sensor.other.collision'), carla.Transform(), attach_to=self.ego)
            self.actors.append(sensor)
            self.sensors.append(sensor)
            sensor.listen(self.collision_events.put)
            for _ in range(10):
                self._lights_at(0)
                self.frame = self.world.tick()
            self._traffic(random.Random(self.scenario['seed']), library)
            self.frame = self.world.tick()
            while not self.collision_events.empty():
                self.collision_events.get_nowait()
            self.previous_position = np.asarray(location(self.ego.get_location()))
            self.previous_front = self._front()
            self.last_info = {}
            return self._observation(None), {'frame': self.frame, 'scenario': self.scenario}
        except RuntimeError as exc:
            raise InvalidAttempt(str(exc)) from exc

    def _traffic(self, rng, library):
        count = self.config.npc_count
        if not count:
            return
        blueprint = library.find('vehicle.tesla.model3')
        blueprint.set_attribute('role_name', 'state_learning_npc')
        points = self.world.get_map().get_spawn_points()
        rng.shuffle(points)
        for pose in points:
            if pose.location.distance(self.ego.get_location()) < 20:
                continue
            actor = self._spawn_vehicle(blueprint, pose)
            if actor:
                self.npcs.append(actor)
                actor.set_autopilot(True, self.tm_port)
                self.tm.auto_lane_change(actor, False)
                self.tm.ignore_lights_percentage(actor, 0)
                self.tm.distance_to_leading_vehicle(actor, 3)
                self.tm.set_desired_speed(actor, 20)
            if len(self.npcs) == count:
                break
        if len(self.npcs) != count:
            raise InvalidAttempt(f'Expected {count} NPCs, spawned {len(self.npcs)}')

    def _observation(self, image):
        pose = self.ego.get_transform()
        position = np.asarray(location(pose.location))
        route = self.manifest['route']
        index = self.tracker.index
        target = route[index]
        _, lane_side = ego_coordinates(position - np.asarray(target['position']), target['yaw'])
        heading = math.radians(target['yaw'] - pose.rotation.yaw)
        speed = self.ego.get_velocity().length()
        cap = min(self.config.speed_cap_kmh, self.ego.get_speed_limit() or self.config.speed_cap_kmh) / 3.6
        goal_distance = float(np.linalg.norm(position - np.asarray(route[-1]['position'])))
        values = [speed / 15, cap / 15, goal_distance / 100,
                  (self.tracker.cumulative[-1] - self.tracker.frontier) / 500,
                  lane_side / 4, math.sin(heading), math.cos(heading)]
        for distance in (5, 10, 20, 30, 45):
            upcoming = min(len(route) - 1, int(np.searchsorted(self.tracker.cumulative, self.tracker.frontier + distance)))
            x, y = ego_coordinates(np.asarray(route[upcoming]['position']) - position, pose.rotation.yaw)
            values.extend([x / 50, y / 50])
        gap, closing, present = 50, 0, 0
        for other in self.npcs:
            x, y = ego_coordinates(np.asarray(location(other.get_location())) - position, pose.rotation.yaw)
            clearance = x - self.ego.bounding_box.extent.x - other.bounding_box.extent.x
            if 0 < x < 50 and abs(y) < 2 and clearance < gap:
                gap, closing, present = max(0, clearance), speed - other.get_velocity().length(), 1
        values.extend([gap / 50, closing / 15, present])
        light_distance, light_state = 50, 'unknown'
        for line in self.manifest['stop_lines']:
            x, y = ego_coordinates(np.asarray(line['center']) - self.previous_front, pose.rotation.yaw)
            if 0 <= x < light_distance and abs(y) <= line['half_width'] + 1:
                light_distance = x
                light_state = str(self.light_lookup[line['light_id']].get_state()).lower()
        values.extend([light_distance / 50] + [float(light_state == name) for name in ('red', 'yellow', 'green', 'unknown')])
        values.extend(self.previous_action)
        if self.manifest.get('action_mode') in ('steer_pedals_gear', 'steer_throttle_brake'):
            velocity = self.ego.get_velocity()
            forward = pose.get_forward_vector()
            signed_speed = velocity.x * forward.x + velocity.y * forward.y + velocity.z * forward.z
            values.extend([signed_speed / 15, float(self.reverse)])
        if self.manifest.get('task') == 'long_drive_reverse_parking':
            values.extend([float(self.reverse_stage_reached), self.reverse_distance_m / 2.])
        return np.clip(values, -1, 1).astype(np.float32)

    def step(self, action):
        self.previous_action = np.asarray(action[:2], np.float32).clip(-1, 1)
        obs, reward, terminated, truncated, info = super().step(action)
        acceleration = (info['speed_mps'] - self.previous_speed) / DT
        filtered = .2 * acceleration + .8 * self.filtered_acceleration
        jerk = (filtered - self.filtered_acceleration) / DT
        penalty = .02 * min(abs(jerk), 10.0) * DT
        reward -= penalty
        info.update(reward=reward, reward_jerk_mps3=float(jerk), jerk_penalty=float(penalty))
        self.previous_speed, self.filtered_acceleration = info['speed_mps'], filtered
        return obs, reward, terminated, truncated, info


class BuiltinExpert:
    """CARLA BasicAgent using the frozen route; no autopilot teleporting."""
    def __init__(self, env):
        from agents.navigation.basic_agent import BasicAgent
        from agents.navigation.local_planner import RoadOption
        self.env = env
        self.agent = BasicAgent(env.ego, target_speed=20, opt_dict={'dt': DT})
        carla_map = env.world.get_map()
        plan = [(carla_map.get_waypoint(carla.Location(*r['position'])), getattr(RoadOption, r['command']))
                for r in env.manifest['route']]
        self.agent.set_global_plan(plan, stop_waypoint_creation=True, clean_queue=True)

    def predict(self, observation, deterministic=True):
        position = np.asarray(location(self.env.ego.get_location()))
        distance = float(np.linalg.norm(position - self.env.manifest['route'][-1]['position']))
        # Terminal braking prevents the expert from circling a consumed waypoint.
        if self.env.tracker.frontier / self.env.tracker.cumulative[-1] >= .98 and distance < 5:
            return np.array([0, -1], np.float32), None
        self.agent.set_target_speed(min(20, self.env.ego.get_speed_limit() or 20))
        control = self.agent.run_step()
        return action_from_pedals(control.steer, control.throttle, control.brake), None
