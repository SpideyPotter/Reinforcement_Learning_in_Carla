"""Human wheel or PS4 demonstrations for the state-policy pipeline. No expert/model controls."""
import argparse
from datetime import datetime
import json
import io
import logging
import os
import queue
from pathlib import Path
import sys
import time

os.environ.setdefault('SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS', '1')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'examples'))
from gamepad_input import GamepadInput
import pygame
import carla
import numpy as np

from .benchmark import location
from .core import action_from_pedals, dump, read_manifest
from .metrics import summarize_episode
from .navigation_view import draw_navigation, prepare_streets, draw_result, result_message
from .state_env import FEATURES, StateDrivingEnv


class SimInput:
    """Use the verified wheel mapping and HID report watchdog; keyboard buttons."""
    def __init__(self, config_path):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'carla_controller'))
        from controller import ReportWatchdog, discover, load_config, mapped
        self.config = load_config(config_path)
        if not self.config.get('mapping_verified'):
            raise ValueError('Verify the sim controller mapping before recording')
        self.device = discover(self.config['device_name'], self.config['joystick_index'])
        self.name = self.device.get_name()
        self.mapped = mapped
        self.watchdog = ReportWatchdog(self.config['vid'], self.config['pid'])
        time.sleep(.15)

    def read(self):
        try:
            if not self.device.get_init() or self.watchdog.warning(self.config['report_timeout']):
                return False, 0., 0., 0.
            steer, gas, brake = self.mapped(
                [self.device.get_axis(i) for i in range(self.device.get_numaxes())], self.config)
            return True, gas * 100, brake * 100, steer
        except pygame.error:
            return False, 0., 0., 0.

    def close(self):
        self.watchdog.close()
        self.device.quit()


def accepted_scenarios(root, manifest):
    accepted = set()
    for path in Path(root).glob('*-transitions.json'):
        data = json.loads(path.read_text())
        if data.get('accepted'):
            if data.get('manifest_sha256') != manifest['sha256'] or data.get('source') not in ('human_ps4', 'human_sim'):
                raise ValueError('This recording folder contains a different benchmark or non-human data')
            accepted.add(data['scenario']['id'])
    return accepted


def select_plan(manifest, plan='pilot', scenario_id=None):
    development = [s for s in manifest['scenarios'] if s['split'] in ('train', 'validation')]
    if scenario_id:
        selected = [s for s in development if s['id'] == scenario_id]
        if not selected:
            raise ValueError('Choose a training/validation scenario; held-out evaluation routes are protected')
        return selected
    if plan == 'full':
        return development
    identifiers = ('route-00-0', 'route-03-0', 'route-08-0')
    selected = [next(s for s in development if s['id'] == name) for name in identifiers]
    return selected


class HumanEpisode:
    def __init__(self, root, manifest, scenario, observation, frame, controller_name, source='human_ps4', features=None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.name = scenario['id'] + '-' + datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        self.path = self.root / (self.name + '-transitions.json')
        self.data = dict(schema_version=1, source=source, controller=controller_name,
                         manifest_sha256=manifest['sha256'], features=features or FEATURES, scenario=scenario,
                         outcome='incomplete', accepted=False, flagged=False, transitions=[])
        self.observation = np.asarray(observation).copy()
        self.frame = frame
        self.rows = []
        self.journal = (self.root / (self.name + '-journal.jsonl')).open('x', encoding='utf-8')
        dump(self.path, self.data)

    @classmethod
    def pending_success(cls, root, manifest, scenario):
        for path in sorted(Path(root).glob(scenario['id'] + '-*-transitions.json'), reverse=True):
            data = json.loads(path.read_text())
            if (data.get('manifest_sha256') == manifest['sha256'] and data.get('outcome') == 'success'
                    and not data.get('accepted') and not data.get('flagged') and not data.get('review_declined')
                    and data.get('transitions')):
                episode = cls.__new__(cls)
                episode.root, episode.path, episode.name = Path(root), path, path.name.removesuffix('-transitions.json')
                episode.data, episode.rows = data, []
                episode.journal = io.StringIO()
                episode.journal.close()
                return episode
        return None

    def append(self, action, observation, reward, terminated, truncated, info, raw):
        if info['frame'] != self.frame + 2:
            raise ValueError('Observation/action timing gap: expected exactly two physics ticks')
        record = dict(frame=self.frame, next_frame=info['frame'], observation=self.observation.tolist(),
                      action=np.asarray(action).tolist(), next_observation=np.asarray(observation).tolist(),
                      reward=reward, terminated=terminated, truncated=truncated,
                      raw_throttle=raw[0], raw_brake=raw[1])
        self.journal.write(json.dumps(record) + '\n')
        self.journal.flush()
        self.data['transitions'].append(record)
        self.rows.append(info)
        self.observation = np.asarray(observation).copy()
        self.frame = info['frame']

    def finish(self, outcome, flagged=False):
        self.data.update(outcome=outcome, flagged=flagged, accepted=False)
        if not self.journal.closed:
            self.journal.close()
        dump(self.path, self.data)
        dump(self.root / (self.name + '-telemetry.json'), self.rows)
        if self.rows:
            rows = [dict(row) for row in self.rows]
            rows[-1]['outcome'] = outcome
            dump(self.root / (self.name + '-metrics.json'), summarize_episode(rows, self.data['scenario'], self.data['source']))

    def accept(self):
        if self.data['outcome'] != 'success' or self.data['flagged'] or not self.data['transitions']:
            raise ValueError('Only successful, unflagged drives can be kept for training')
        if self.data['scenario']['id'] in accepted_scenarios(self.root, {'sha256': self.data['manifest_sha256']}):
            raise ValueError('A kept demonstration already exists for this scenario')
        self.data['accepted'] = True
        dump(self.path, self.data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', default='learning/artifacts/state/benchmark.json')
    parser.add_argument('--out', default='learning/artifacts/state/human-ps4')
    parser.add_argument('--plan', choices=['pilot', 'full'], default='pilot')
    parser.add_argument('--scenario')
    parser.add_argument('--controller-index', type=int)
    parser.add_argument('--check-controller', action='store_true')
    parser.add_argument('--fullscreen', action='store_true')
    parser.add_argument('--ffb', action='store_true')
    parser.add_argument('--ffb-port')
    parser.add_argument('--input', choices=['ps4', 'sim'], default='ps4')
    parser.add_argument('--sim-config', default=str(Path(__file__).resolve().parents[2] / 'carla_controller' / 'config.json'))
    args = parser.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    log = logging.getLogger('learning.recorder')
    log.setLevel(logging.INFO)
    handler = logging.FileHandler(Path(args.out) / 'recorder.log', encoding='utf-8')
    handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
    log.addHandler(handler)
    log.info('Session started: input=%s ffb=%s fullscreen=%s', args.input, args.ffb, args.fullscreen)
    pygame.init()
    pad = env = episode = feedback = None
    original_spectator = None
    outcome, flagged = 'aborted', False
    try:
        pad = SimInput(args.sim_config) if args.input == 'sim' else GamepadInput(args.controller_index)
        if args.check_controller:
            pygame.event.pump()
            print({'controller': pad.name, 'input': pad.read()})
            return
        if args.ffb:
            if args.input != 'sim':
                raise ValueError('--ffb requires --input sim')
            from .recorder_feedback import RecorderFeedback
            feedback = RecorderFeedback(pad.config, pad.watchdog, args.ffb_port)
        manifest = read_manifest(args.manifest)
        selected = select_plan(manifest, args.plan, args.scenario)
        kept = accepted_scenarios(args.out, manifest)
        todo = [s for s in selected if s['id'] not in kept]
        if not todo:
            print('All requested demonstrations are already kept. Ready for human-only BC training.')
            return
        screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN) if args.fullscreen else pygame.display.set_mode((1280, 720))
        pygame.display.set_caption('HUMAN recording | X start/keep | Options pause | Circle retry | Esc quit')
        font = pygame.font.Font(None, 27)
        screen.fill((17, 24, 39))
        screen.blit(font.render('Loading Town02. Keep sticks centered and triggers released.', True, (255, 255, 255)), (20, 30))
        pygame.display.flip()
        env = StateDrivingEnv(args.manifest, render_view=True)
        prepare_streets(env)
        print(f'Map ready: {len(env.navigation_streets)} street lanes cached.', flush=True)
        original_spectator = env.world.get_spectator().get_transform()
        previous_buttons = set()
        mode, info, obs, frame = 'reset', {}, None, None
        reverse = False
        speed_font = pygame.font.Font(None, 100)
        preview = None
        camera_transform = None
        images = queue.Queue(maxsize=2)
        camera_seen = time.monotonic()
        def receive_image(image):
            try:
                images.put_nowait(image)
            except queue.Full:
                try:
                    images.get_nowait()
                except queue.Empty:
                    pass
                try:
                    images.put_nowait(image)
                except queue.Full:
                    pass
        clock = pygame.time.Clock()
        while todo:
            clock.tick(10)
            keys = set()
            quit_requested = False
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    quit_requested = True
                elif event.type == pygame.KEYDOWN:
                    keys.add(event.key)
            valid, gas, brake, steer = pad.read()
            if not valid:
                outcome = 'input_disconnected'
                print('Controller input lost: ' + pad.watchdog.warning(pad.config['report_timeout']) if args.input == 'sim' else 'Controller disconnected', flush=True)
                if env.ego:
                    env.ego.apply_control(carla.VehicleControl(brake=1))
                break
            pressed = set() if args.input == 'sim' else {b for b in (pygame.CONTROLLER_BUTTON_A, pygame.CONTROLLER_BUTTON_B,
                                   pygame.CONTROLLER_BUTTON_START) if pad.device.get_button(b)}
            edges, previous_buttons = pressed - previous_buttons, pressed
            start = pygame.CONTROLLER_BUTTON_A in edges or pygame.K_RETURN in keys
            retry = pygame.CONTROLLER_BUTTON_B in edges or pygame.K_r in keys
            pause = pygame.CONTROLLER_BUTTON_START in edges or pygame.K_p in keys
            if quit_requested or pygame.K_ESCAPE in keys:
                break
            if mode == 'reset':
                reverse = False
                scenario = todo[0]
                obs, _ = env.reset(options={'scenario': scenario})
                # Exactly one RGB sensor, for the driver's fullscreen view only.
                # It does not change the state observation or dataset schema.
                while not images.empty():
                    images.get_nowait()
                blueprint = env.world.get_blueprint_library().find('sensor.camera.rgb')
                for key, value in [('image_size_x', '1920'), ('image_size_y', '1080'),
                                   ('fov', '90'), ('sensor_tick', '0.0')]:
                    blueprint.set_attribute(key, value)
                camera = env.world.spawn_actor(blueprint,
                    carla.Transform(carla.Location(x=-7, z=3.5), carla.Rotation(pitch=-16)), attach_to=env.ego)
                env.actors.append(camera)
                env.sensors.append(camera)
                camera.listen(receive_image)
                # Warm up the rendering pipeline before the first recorded action.
                for _ in range(6):
                    env.frame = env.world.tick()
                first_image = images.get(timeout=10)
                camera_transform = first_image.transform
                pixels = np.frombuffer(first_image.raw_data, np.uint8).reshape(first_image.height, first_image.width, 4)
                preview = pygame.surfarray.make_surface(pixels[:, :, :3][:, :, ::-1].swapaxes(0, 1))
                camera_seen = time.monotonic()
                env.previous_position = np.asarray(location(env.ego.get_location()))
                env.previous_front = env._front()
                obs = env._observation(None)
                frame = env.frame
                mode, info, flagged, outcome = 'ready', {}, False, 'aborted'
                print(f'READY: {scenario["id"]}; Enter starts; F enables feedback; G flags.', flush=True)
                log.info('READY %s; %s demonstrations remaining', scenario['id'], len(todo))
                recovered = HumanEpisode.pending_success(args.out, manifest, scenario)
                if recovered:
                    episode = recovered
                    mode, outcome, flagged = 'finished', 'success', False
                    info = {'speed_mps': 0., 'goal_distance_m': 0.}
                    log.info('RECOVERED SUCCESS %s; %s transitions; Enter keeps, R declines', scenario['id'], len(episode.data['transitions']))
            if retry:
                log.info('Retry requested: scenario=%s mode=%s ffb_error=%s', scenario['id'], mode, feedback.error if feedback else '')
                if feedback and feedback.error:
                    feedback.refresh(False, 0, toggle=True)
                if episode:
                    if mode == 'finished' and episode.data.get('outcome') == 'success':
                        episode.data['review_declined'] = True
                    if episode.rows or mode != 'finished':
                        episode.finish(outcome if mode == 'finished' else 'aborted', flagged)
                    else:
                        dump(episode.path, episode.data)
                    episode = None
                mode = 'reset'
                continue
            if mode == 'finished' and start:
                if outcome == 'success' and not flagged:
                    episode.accept()
                    print(f"Kept your drive: {episode.path}", flush=True)
                    log.info('ACCEPTED %s; transitions=%s; file=%s', scenario['id'], len(episode.data['transitions']), episode.path)
                    todo.pop(0)
                    episode = None
                    mode = 'reset'
                    continue
            elif mode == 'ready' and start and not (feedback and feedback.error):
                episode = HumanEpisode(args.out, manifest, scenario, obs, frame, pad.name, 'human_sim' if args.input == 'sim' else 'human_ps4', manifest.get('features', FEATURES))
                mode = 'driving'
                log.info('DRIVING %s', scenario['id'])
            elif pause and mode in ('driving', 'paused'):
                mode = 'paused' if mode == 'driving' else 'driving'
                log.info('User changed mode: %s', mode)
            if pygame.K_q in keys and manifest.get('action_mode') == 'steer_pedals_gear':
                if env.ego.get_velocity().length() < .28:
                    reverse = not reverse
                    log.info('Gear selected: %s', 'REVERSE' if reverse else 'FORWARD')
                else:
                    log.info('Gear change ignored: stop below 1 km/h first')
            if pygame.K_g in keys and mode in ('driving', 'paused'):
                flagged = not flagged
            if feedback:
                feedback.refresh(mode == 'driving', info.get('speed_mps', 0) * 3.6, pygame.K_f in keys)
                if feedback.error and mode == 'driving':
                    mode = 'paused'
                    env.ego.apply_control(carla.VehicleControl(brake=1))
                    flagged = True
                    log.error('Paused by FFB fault: %s', feedback.error)
                    if episode:
                        episode.data.setdefault('diagnostics', []).append({'cause': 'ffb_fault', 'detail': feedback.error, 'frame': env.frame})
                    feedback.refresh(False, 0)
            if mode == 'driving':
                action = action_from_pedals(steer, gas / 100, brake / 100)
                if manifest.get('action_mode') == 'steer_pedals_gear':
                    action = np.r_[action, -1. if reverse else 1.].astype(np.float32)
                obs, reward, terminated, truncated, info = env.step(action)
                episode.append(action, obs, reward, terminated, truncated, info, (gas / 100, brake / 100))
                if terminated or truncated:
                    outcome = info['outcome']
                    episode.finish(outcome, flagged)
                    mode = 'finished'
                    print(' | '.join(result_message(outcome, flagged)), flush=True)
                    log.info('FINISHED %s: outcome=%s flagged=%s steps=%s', scenario['id'], outcome, flagged, len(episode.data['transitions']))
            latest = None
            while True:
                try:
                    latest = images.get_nowait()
                except queue.Empty:
                    break
            if latest is not None:
                camera_transform = latest.transform
                pixels = np.frombuffer(latest.raw_data, np.uint8).reshape(latest.height, latest.width, 4)
                preview = pygame.surfarray.make_surface(pixels[:, :, :3][:, :, ::-1].swapaxes(0, 1))
                camera_seen = time.monotonic()
            if mode != 'driving':
                camera_seen = time.monotonic()
            elif time.monotonic() - camera_seen > 2:
                mode, flagged = 'paused', True
                env.ego.apply_control(carla.VehicleControl(brake=1))
                print('Camera stalled: paused and flagged. R retries.', flush=True)
                log.error('Paused by camera stall: scenario=%s frame=%s', scenario['id'], env.frame)
                if episode:
                    episode.data.setdefault('diagnostics', []).append({'cause': 'camera_stall', 'frame': env.frame})
            if feedback:
                feedback.refresh(mode == 'driving', info.get('speed_mps', 0) * 3.6)
            status = f'{mode.upper()} | {scenario["id"]} | {scenario["split"]}'
            if mode == 'finished':
                status += f' | {outcome.upper()}'
            lines = [f'{status} | {len(todo)} drives left | Flagged: {flagged}',
                     f"{'REVERSE' if reverse else 'FORWARD'} | Goal {info.get('goal_distance_m', env.tracker.cumulative[-1]):.1f} m | Steer {steer:+.2f} Gas {gas:.0f}% Brake {brake:.0f}%",
                     'Enter: start / KEEP | Q: reverse | P: pause | R: retry | G: flag | Esc: quit',
                     'Follow map; PARK in yellow bay and hold brake 2s.' if 'parking_goal' in env.manifest else 'Follow top-right map; obey countdown; STOP marks your destination.',
                     ('FFB: ' + (('LINK FAULT - F reconnects; R retries drive. ' + feedback.error) if feedback.error else (feedback.warning or ('ON' if feedback.enabled else 'OFF - center wheel, F while driving')))) if feedback else 'FFB disabled']
            screen.fill((17, 24, 39))
            if preview is not None:
                screen.blit(pygame.transform.scale(preview, screen.get_size()), (0, 0))
            if camera_transform is not None:
                draw_navigation(screen, env, camera_transform, font, mode)
            overlay = pygame.Surface((min(1100, screen.get_width() - 320), 165), pygame.SRCALPHA)
            overlay.fill((10, 16, 26, 195))
            screen.blit(overlay, (0, 0))
            for i, line in enumerate(lines):
                screen.blit(font.render(line, True, (120, 220, 255) if i == 0 else (235, 240, 250)), (16, 15 + i * 30))
            speed_label = speed_font.render(str(round(info.get('speed_mps', 0) * 3.6)), True, 'white', (10, 16, 26))
            screen.blit(speed_label, (24, screen.get_height() - speed_label.get_height() - 20))
            if mode == 'finished':
                draw_result(screen, outcome, flagged, recovered=bool(episode and not episode.rows))
            pygame.display.flip()
        if not todo:
            print('Pilot/session complete. Your kept training and validation drives are ready for BC.', flush=True)
    except Exception:
        log.exception('Recorder failed')
        outcome = 'invalid'
        raise
    finally:
        if feedback:
            feedback.close()
        if episode and not episode.journal.closed:
            episode.finish(outcome, flagged)
        if env:
            if original_spectator:
                env.world.get_spectator().set_transform(original_spectator)
            env.close()
        if pad:
            pad.close()
        pygame.quit()
        log.info('Session closed: outcome=%s', outcome)
        handler.close()
        log.removeHandler(handler)


if __name__ == '__main__':
    main()

