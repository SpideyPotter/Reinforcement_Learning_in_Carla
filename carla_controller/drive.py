"""CARLA wheel client: synchronous simulation, chase camera, fail-safe braking."""
import argparse
from pathlib import Path
import queue
import time

import carla
import numpy as np
import pygame

from controller import ReportWatchdog, discover, load_config, mapped
from tuning import DEFAULT_PATH, load_settings


class Keyboard:
    """Add future wheel buttons here alongside keyboard commands."""
    def __init__(self):
        self.reverse = False
        self.armed = False

    def update(self, events, speed, released):
        for event in events:
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
                if event.key == pygame.K_r and speed < 1:
                    self.reverse = not self.reverse
                if event.key == pygame.K_RETURN and released:
                    self.armed = True
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(Path(__file__).with_name('config.json')))
    parser.add_argument('--joystick-index', type=int)
    parser.add_argument('--host')
    parser.add_argument('--port', type=int)
    parser.add_argument('--map')
    parser.add_argument('--attach', type=int, help='Existing vehicle actor ID; never destroyed')
    parser.add_argument('--seconds', type=float, default=0, help='Optional automatic exit for smoke tests')
    parser.add_argument('--preview', action='store_true', help='Camera preview with full brake; cannot arm')
    parser.add_argument('--ffb', action='store_true', help='Enable modeled serial feedback; F toggles output')
    parser.add_argument('--ffb-port', help='Optional controller USB COM port')
    parser.add_argument('--ffb-settings', default=str(DEFAULT_PATH), help='Saved host feedback tuning file')
    parser.add_argument('--no-dashboard', action='store_true', help='Hide tuning panel; keep saved feedback settings')
    args = parser.parse_args()
    config = load_config(args.config)
    for key in ('host', 'port', 'map'):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    if not config['mapping_verified'] and not args.preview:
        raise RuntimeError('Run probe.py and confirm all axes/inversions, then set mapping_verified=true in config.json. No vehicle was spawned.')
    pygame.init()
    world = original_settings = vehicle = camera = watchdog = None
    feedback = None
    dashboard = None
    feedback_error = ''
    spawned_vehicle = False
    previous_control = None
    try:
        joystick = discover(config['device_name'], args.joystick_index if args.joystick_index is not None else config['joystick_index'])
        for key in ('steering', 'throttle', 'brake'):
            if config[key]['axis'] >= joystick.get_numaxes():
                raise ValueError(f'{key} axis is outside joystick axis count')
        watchdog = ReportWatchdog(config['vid'], config['pid'])
        if args.ffb:
            from ffb import Feedback
            tuning = load_settings(args.ffb_settings)
            if not args.no_dashboard:
                from dashboard import Dashboard
                dashboard = Dashboard(tuning, args.ffb_settings)
            feedback = Feedback(config['vid'], config['pid'], args.ffb_port, settings=tuning)
        client = carla.Client(config['host'], config['port'])
        client.set_timeout(30)
        if client.get_client_version() != client.get_server_version():
            raise RuntimeError('CARLA client/server versions differ')
        world = client.get_world()
        if world.get_map().name.split('/')[-1] != config['map']:
            if args.attach is not None:
                raise RuntimeError('Attached vehicle must be in the requested map')
            world = client.load_world(config['map'])
        original_settings = world.get_settings()
        if original_settings.synchronous_mode:
            raise RuntimeError('World is already synchronous; stop the other tick owner first')
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = config['fixed_delta_seconds']
        settings.no_rendering_mode = False
        world.apply_settings(settings)
        if args.attach is not None:
            vehicle = world.get_actor(args.attach)
            if vehicle is None or not vehicle.type_id.startswith('vehicle.'):
                raise RuntimeError('Attach ID is not a vehicle')
            previous_control = vehicle.get_control()
        else:
            blueprint = world.get_blueprint_library().find('vehicle.tesla.model3')
            blueprint.set_attribute('role_name', 'hero')
            for transform in world.get_map().get_spawn_points():
                vehicle = world.try_spawn_actor(blueprint, transform)
                if vehicle:
                    spawned_vehicle = True
                    break
            if vehicle is None:
                raise RuntimeError('No free vehicle spawn points')
        vehicle.set_autopilot(False)
        vehicle.apply_control(carla.VehicleControl(brake=1))
        blueprint = world.get_blueprint_library().find('sensor.camera.rgb')
        blueprint.set_attribute('image_size_x', '960')
        blueprint.set_attribute('image_size_y', '540')
        blueprint.set_attribute('fov', '100')
        camera = world.spawn_actor(blueprint, carla.Transform(carla.Location(x=-6, z=3), carla.Rotation(pitch=-15)), attach_to=vehicle)
        frames = queue.Queue(maxsize=2)

        def receive(image):
            try:
                frames.put_nowait(image)
            except queue.Full:
                try:
                    frames.get_nowait()
                except queue.Empty:
                    pass
                try:
                    frames.put_nowait(image)
                except queue.Full:
                    pass

        camera.listen(receive)
        screen = pygame.display.set_mode((1320, 720) if dashboard else (960, 540))
        pygame.display.set_caption('CARLA Town10 - wheel control')
        font = pygame.font.Font(None, 24)
        clock = pygame.time.Clock()
        keyboard = Keyboard()
        start = time.monotonic()
        camera_seen = start
        last_surface = None
        print(f'Driving client ready: {world.get_map().name}, vehicle {vehicle.id}. Release accelerator and press Enter to arm.', flush=True)
        while not args.seconds or time.monotonic() - start < args.seconds:
            events = pygame.event.get()
            off_requested = dashboard.handle(events) if dashboard else False
            if dashboard:
                feedback.settings = dashboard.settings
            warning = watchdog.warning(config['report_timeout'])
            steer, throttle, brake = 0., 0., 1.
            try:
                if any(e.type == pygame.JOYDEVICEREMOVED and e.instance_id == joystick.get_instance_id() for e in events):
                    raise RuntimeError('Joystick disconnected')
                steer, throttle, brake = mapped([joystick.get_axis(i) for i in range(joystick.get_numaxes())], config)
            except (pygame.error, RuntimeError, ValueError) as exc:
                warning = str(exc)
            velocity = vehicle.get_velocity()
            speed = 3.6 * (velocity.x ** 2 + velocity.y ** 2 + velocity.z ** 2) ** 0.5
            if not keyboard.update(events, speed, throttle < 0.05 and not warning):
                break
            if args.preview:
                keyboard.armed = False
                warning = 'PREVIEW: full brake; confirm mapping with probe before driving'
            if time.monotonic() - camera_seen > 2:
                warning = 'Camera stalled: FULL BRAKE'
            if warning:
                keyboard.armed = False
            if not keyboard.armed:
                throttle, brake = 0., 1.
                warning = warning or 'Release accelerator, then Enter to arm'
            control = carla.VehicleControl(steer=steer, throttle=throttle, brake=brake,
                                         reverse=keyboard.reverse, gear=-1 if keyboard.reverse else 1,
                                         hand_brake=bool(pygame.key.get_pressed()[pygame.K_SPACE]))
            if feedback is not None:
                try:
                    if warning or not keyboard.armed or args.preview or off_requested:
                        if feedback.enabled:
                            feedback.off()
                    elif any(e.type == pygame.KEYDOWN and e.key == pygame.K_f for e in events):
                        if feedback.enabled:
                            feedback.off()
                        else:
                            feedback.arm()
                        feedback_error = ''
                    feedback.update(speed)
                    if not feedback.enabled and time.monotonic() - feedback.last_telemetry >= 0.2:
                        feedback.exchange('ffb status')
                except Exception as exc:
                    feedback_error = str(exc)
                    try:
                        feedback.off()
                    except Exception:
                        pass
                    keyboard.armed = False
                    control.throttle, control.brake = 0., 1.
                    warning = 'FFB fault: ' + feedback_error
            vehicle.apply_control(control)
            world.tick(5.)
            latest = None
            while True:
                try:
                    latest = frames.get_nowait()
                except queue.Empty:
                    break
            if latest is not None:
                pixels = np.frombuffer(latest.raw_data, dtype=np.uint8).reshape(latest.height, latest.width, 4)
                last_surface = pygame.surfarray.make_surface(pixels[:, :, :3][:, :, ::-1].swapaxes(0, 1))
                camera_seen = time.monotonic()
            screen.fill('black')
            if last_surface is not None:
                screen.blit(last_surface, (0, 90 if dashboard else 0))
            if feedback is not None:
                warning = warning or feedback_error or ('FFB ON' if feedback.enabled else 'FFB OFF; center wheel and press F')
            lines = [f'{speed:5.1f} km/h | Steer {steer:+.2f} | Throttle {throttle:.2f} | Brake {brake:.2f} | Reverse {keyboard.reverse}',
                     'Enter: drive | F: feedback | R: reverse | Space: handbrake | Esc: quit', warning]
            pygame.draw.rect(screen, (15, 15, 20), (0, 0, 960, 85))
            for i, line in enumerate(lines):
                screen.blit(font.render(line, True, (255, 100, 80) if i == 2 else 'white'), (10, 8 + i * 25))
            if dashboard:
                dashboard.draw(screen, feedback, speed, throttle, brake, warning,
                               keyboard.armed, watchdog.warning(config['report_timeout']))
            pygame.display.flip()
            clock.tick(round(1 / config['fixed_delta_seconds']))
    finally:
        # Independent cleanup steps ensure a camera failure cannot skip settings restoration.
        def cleanup(label, action):
            try:
                action()
            except Exception as exc:
                print(f'Cleanup {label}: {exc}', flush=True)
        if feedback is not None:
            cleanup('feedback', feedback.close)
        if vehicle is not None:
            cleanup('brake', lambda: vehicle.apply_control(carla.VehicleControl(brake=1)))
        if camera is not None:
            cleanup('camera stop', camera.stop)
            cleanup('camera destroy', camera.destroy)
        if spawned_vehicle:
            cleanup('vehicle destroy', vehicle.destroy)
        elif vehicle is not None and previous_control is not None:
            print('Attached vehicle left stopped with full brake; autopilot remains disabled.', flush=True)
        if world is not None and original_settings is not None:
            cleanup('world settings', lambda: world.apply_settings(original_settings))
        if watchdog is not None:
            cleanup('USB reader', watchdog.close)
        if dashboard is not None:
            cleanup('dashboard', dashboard.close)
        pygame.quit()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        raise SystemExit(f'ERROR: {exc}')
