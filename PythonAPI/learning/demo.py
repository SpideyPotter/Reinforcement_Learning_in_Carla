"""Visible, real-time chase view of an existing learned policy (no RGB sensor)."""
import argparse
import json
from pathlib import Path
import time

import carla
import pygame
import torch
from stable_baselines3 import PPO

from .core import dump
from .state_env import StateDrivingEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', default='learning/artifacts/state/benchmark.json')
    parser.add_argument('--model', default='learning/artifacts/state/bc/best.zip')
    parser.add_argument('--scenario', default='route-10-1')
    parser.add_argument('--minutes', type=float, default=10)
    parser.add_argument('--status', default='learning/artifacts/state/live-demo.json')
    args = parser.parse_args()
    torch.set_num_threads(2)
    pygame.init()
    screen = pygame.display.set_mode((680, 230))
    pygame.display.set_caption('CARLA learned-policy demo | Space pause | R restart | Esc stop')
    font = pygame.font.Font(None, 27)
    title_font = pygame.font.Font(None, 34)
    env = None
    previous_spectator = None
    started = time.monotonic()
    status = {'running': False, 'model': str(Path(args.model).resolve()), 'scenario': args.scenario}
    try:
        screen.fill((17, 24, 39))
        screen.blit(font.render('Loading Town02 and the learned checkpoint...', True, (230, 235, 245)), (20, 35))
        pygame.display.flip()
        env = StateDrivingEnv(args.manifest, render_view=True)
        meta = json.loads((Path(args.model).parent / 'training.json').read_text())
        if meta['manifest_sha256'] != env.benchmark['sha256']:
            raise ValueError('Checkpoint and benchmark differ')
        scenario = next(s for s in env.benchmark['scenarios'] if s['id'] == args.scenario)
        model = PPO.load(args.model, device='cpu')
        spectator = env.world.get_spectator()
        previous_spectator = spectator.get_transform()
        paused, reset, finished = False, True, False
        restart_at = time.monotonic() + 8
        clock = pygame.time.Clock()
        info = {}
        attempt = 0
        status['running'] = True
        label = 'IMITATION MODEL' if 'bc' in str(args.model).lower() else 'PPO MODEL'
        while time.monotonic() - started < args.minutes * 60:
            clock.tick(10)
            stop = False
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    stop = True
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                    reset, finished, restart_at = True, False, 0
            if stop:
                break
            if reset:
                obs, _ = env.reset(options={'scenario': scenario})
                reset, finished = False, False
                attempt += 1
                info = {}
            pose = env.ego.get_transform()
            spectator.set_transform(carla.Transform(pose.transform(carla.Location(x=-8, z=4)),
                                                    carla.Rotation(pitch=-18, yaw=pose.rotation.yaw)))
            if not paused and not finished and time.monotonic() >= restart_at:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, terminal, truncated, info = env.step(action)
                finished = terminal or truncated
                if finished:
                    env.ego.apply_control(carla.VehicleControl(brake=1))
                    restart_at = time.monotonic() + 8
                    print(f"Attempt {attempt}: {info['outcome']} at {info['completion']:.1%}", flush=True)
            elif finished and not paused and time.monotonic() >= restart_at:
                reset = True
            status.update(attempt=attempt, paused=paused, finished=finished, info=info)
            dump(args.status, status)
            screen.fill((17, 24, 39))
            screen.blit(title_font.render(f'{label} — live autonomous control', True, (115, 210, 255)), (18, 14))
            mode = 'PAUSED' if paused else (info.get('outcome', '').upper() if finished else 'DRIVING')
            lines = [f'Town02 | {args.scenario} | Attempt {attempt} | {mode}',
                     f"Speed: {info.get('speed_mps', 0) * 3.6:.1f} km/h   Route: {info.get('completion', 0):.0%}",
                     f"Steering: {info.get('steer', 0):+.2f}   Throttle/brake: {info.get('longitudinal', 0):+.2f}",
                     'Watch the CarlaUE4 window for the chase-camera view.',
                     'Space: pause/resume   R: restart   Esc / close: stop',
                     'Current model is unreliable. Failed attempts repeat after 8 seconds.']
            for index, line in enumerate(lines):
                screen.blit(font.render(line, True, (230, 235, 245)), (18, 57 + index * 27))
            pygame.display.flip()
    except Exception as exc:
        status['error'] = repr(exc)
        raise
    finally:
        status['running'] = False
        dump(args.status, status)
        if env:
            if previous_spectator is not None:
                env.world.get_spectator().set_transform(previous_spectator)
            env.close()
        pygame.quit()


if __name__ == '__main__':
    main()
