"""CLI: python -m learning --help (run from PythonAPI)."""
import argparse
import json
from pathlib import Path
import sys
import time
from datetime import datetime

import numpy as np

from .core import action_from_pedals, dump, read_manifest


def connection(args):
    import carla
    client = carla.Client(args.host, args.port)
    client.set_timeout(120)
    return client


def environment(args, pool='train'):
    from .environment import DrivingEnv
    return DrivingEnv(args.manifest, args.host, args.port, args.tm_port, pool)


def collect(args):
    import pygame
    from .data import Recorder
    from .metrics import summarize_episode
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'examples'))
    from gamepad_input import GamepadInput
    manifest = read_manifest(args.manifest)
    choices = [s for s in manifest['scenarios'] if s['id'] == args.scenario]
    if not choices or choices[0]['split'] not in ('train', 'val', 'test', 'recovery'):
        raise ValueError('Choose a demonstration scenario: train-NN, val-NN, test-NN, or recovery-NN')
    scenario = choices[0]
    pygame.init()
    screen = pygame.display.set_mode((960, 600))
    font = pygame.font.Font(None, 25)
    pad = env = recorder = None
    outcome, rows = 'aborted', []
    try:
        pad = GamepadInput(args.controller_index)
        env = environment(args)
        obs, _ = env.reset(options={'scenario': scenario})
        directory = Path(args.out) / (args.scenario + '-' + datetime.now().strftime('%Y%m%d-%H%M%S'))
        recorder = Recorder(directory, manifest['sha256'], scenario, obs)
        print(f'Recording {directory}. F flags samples, P pauses, Escape aborts. Stop at the goal.', flush=True)
        clock = pygame.time.Clock()
        flagged, paused = False, False
        while True:
            clock.tick(10)
            quit_requested = False
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    quit_requested = True
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_f:
                    flagged = not flagged
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_p:
                    paused = not paused
            if quit_requested:
                break
            valid, gas, brake, steer = pad.read()
            if not valid:
                env.ego.apply_control(__import__('carla').VehicleControl(brake=1))
                outcome = 'input_disconnected'
                break
            if not paused:
                action = action_from_pedals(steer, gas / 100, brake / 100)
                next_obs, _, terminated, truncated, info = env.step(action)
                recorder.append(action, next_obs, info, flagged, gas > 5 and brake > 5)
                rows.append(info)
                obs = next_obs
                if terminated or truncated:
                    outcome = info['outcome']
                    break
            image = pygame.surfarray.make_surface(env.render().swapaxes(0, 1))
            screen.fill((0, 0, 0))
            screen.blit(pygame.transform.scale(image, (960, 540)), (0, 0))
            command = ('LANE', 'LEFT', 'RIGHT', 'STRAIGHT', 'CHANGE LEFT', 'CHANGE RIGHT')[int(np.argmax(obs['state'][1:]))]
            last = rows[-1] if rows else {}
            text = f"{command} | {obs['state'][0] * 54:.0f} km/h | goal {last.get('goal_distance_m', manifest['length_m']):.0f} m | F flagged={flagged} | P paused={paused}"
            screen.blit(font.render(text, True, (255, 255, 255)), (10, 554))
            pygame.display.flip()
    except KeyboardInterrupt:
        outcome = 'aborted'
    except Exception:
        outcome = 'invalid'
        raise
    finally:
        if recorder:
            recorder.close(outcome)
            if rows:
                rows[-1]['outcome'] = outcome
                dump(recorder.directory / 'metrics.json', summarize_episode(rows, scenario, 'human'))
            print(f'Episode {outcome}; review before accepting it.', flush=True)
        if env:
            env.close()
        if pad:
            pad.close()
        pygame.quit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=2000)
    parser.add_argument('--tm-port', type=int, default=8000)
    parser.add_argument('--manifest', default='learning/artifacts/benchmark.json')
    parser.add_argument('--verbose', action='store_true')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('freeze', help='Select and freeze the fixed route and all scenario pools')
    sub.add_parser('doctor', help='Check environment, GPU and server')
    c = sub.add_parser('collect', help='Record a PS4 demonstration')
    c.add_argument('--scenario', required=True)
    c.add_argument('--out', default='learning/artifacts/demos')
    c.add_argument('--controller-index', type=int)
    r = sub.add_parser('review', help='Explicitly accept/reject a demonstration after inspection')
    r.add_argument('episode')
    r.add_argument('--accept', action='store_true', help='Without this flag, reject')
    b = sub.add_parser('build', help='Build the reviewed dataset index')
    b.add_argument('--root', default='learning/artifacts/demos')
    b.add_argument('--out', default='learning/artifacts/dataset.json')
    legacy = sub.add_parser('legacy-audit')
    legacy.add_argument('csv')
    legacy.add_argument('--out', required=True)
    for name in ('train-bc', 'train-rl'):
        t = sub.add_parser(name)
        t.add_argument('--out', required=True)
        t.add_argument('--seed', type=int, default=0)
        t.add_argument('--device', default='auto')
        t.add_argument('--resume', action='store_true')
        if name == 'train-bc':
            t.add_argument('--dataset', default='learning/artifacts/dataset.json')
            t.add_argument('--epochs', type=int, default=50)
        else:
            t.add_argument('--bc', required=True)
            t.add_argument('--steps', type=int, default=200000)
    e = sub.add_parser('evaluate')
    e.add_argument('--model', required=True)
    e.add_argument('--out', required=True)
    e.add_argument('--pool', choices=['validation', 'evaluation'], default='evaluation')
    e.add_argument('--videos', action='store_true')
    e.add_argument('--device', default='auto')
    o = sub.add_parser('offline-metrics')
    o.add_argument('--model', required=True)
    o.add_argument('--dataset', default='learning/artifacts/dataset.json')
    o.add_argument('--out', required=True)
    comparison = sub.add_parser('compare')
    comparison.add_argument('--il', required=True)
    comparison.add_argument('--rl', nargs='+', required=True)
    comparison.add_argument('--out', required=True)
    human = sub.add_parser('human-metrics', help='Aggregate all human attempts, including failures')
    human.add_argument('--root', default='learning/artifacts/demos')
    human.add_argument('--out', required=True)
    smoke = sub.add_parser('smoke')
    smoke.add_argument('--resets', type=int, default=3)
    smoke.add_argument('--steps', type=int, default=20)
    smoke.add_argument('--out', default='learning/artifacts/smoke.json')
    args = parser.parse_args()
    if args.verbose:
        import logging
        logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    if args.command == 'freeze':
        from .benchmark import freeze
        manifest = freeze(connection(args), args.manifest)
        print(f"Frozen {manifest['length_m']:.1f} m route: {args.manifest}")
    elif args.command == 'doctor':
        import importlib.metadata
        import torch
        result = {'packages': {p: importlib.metadata.version(p) for p in ['torch', 'stable-baselines3', 'gymnasium', 'numpy', 'pygame', 'networkx']},
                  'cuda': torch.cuda.is_available(), 'cuda_runtime': torch.version.cuda}
        if result['cuda']:
            result['gpu'] = torch.cuda.get_device_name()
            result['cuda_test'] = float((torch.ones(32, device='cuda') @ torch.ones(32, device='cuda')).cpu())
        try:
            client = connection(args)
            result['carla_server'] = client.get_server_version()
            result['map'] = client.get_world().get_map().name
        except RuntimeError as exc:
            result['server_error'] = str(exc)
        dump('learning/artifacts/environment.json', result)
        print(json.dumps(result, indent=2))
    elif args.command == 'collect':
        collect(args)
    elif args.command == 'review':
        from .data import review
        review(args.episode, args.accept)
    elif args.command == 'build':
        from .data import build_index
        result = build_index(args.root, args.manifest, args.out)
        print(f"Built {len(result['samples'])} samples from {len(result['episodes'])} reviewed episodes")
    elif args.command == 'legacy-audit':
        from .data import legacy_pairs
        dump(args.out, legacy_pairs(args.csv))
    elif args.command == 'compare':
        from .metrics import compare
        compare(args.il, args.rl, args.out)
    elif args.command == 'human-metrics':
        from .metrics import write_results
        records = [json.loads(p.read_text()) for p in Path(args.root).glob('*/metrics.json')]
        records = [r for r in records if r['outcome'] not in ('invalid', 'aborted', 'input_disconnected')]
        if not records:
            raise ValueError('No completed human attempts')
        write_results(args.out, records)
        dump(Path(args.out) / 'note.json', {'comparison': 'Descriptive human baseline, not paired with held-out model scenarios; includes failed completed attempts.'})
    elif args.command == 'offline-metrics':
        from stable_baselines3 import PPO
        from torch.utils.data import DataLoader
        from .training import Demonstrations, offline_metrics
        index = json.loads(Path(args.dataset).read_text())
        dump(args.out, offline_metrics(PPO.load(args.model), DataLoader(Demonstrations(index, 'test'), batch_size=64)))
    else:
        env = environment(args)
        try:
            if args.command == 'train-bc':
                from .training import train_bc
                train_bc(env, args.dataset, args.out, args.seed, args.epochs, args.device, args.resume)
            elif args.command == 'train-rl':
                from .training import train_rl
                train_rl(env, args.bc, args.out, args.seed, args.steps, args.device, args.resume)
            elif args.command == 'evaluate':
                from stable_baselines3 import PPO
                from .evaluation import evaluate
                model = PPO.load(args.model, device=args.device)
                parent = Path(args.model).parent
                provenance = parent / ('transfer.json' if (parent / 'transfer.json').exists() else 'selection.json')
                if json.loads(provenance.read_text())['manifest_sha256'] != env.manifest['sha256']:
                    raise ValueError('Model benchmark does not match evaluation manifest')
                scenarios = [s for s in env.manifest['scenarios'] if s['split'] == args.pool]
                evaluate(env, model, scenarios, args.out, str(Path(args.model).resolve()), args.videos)
            elif args.command == 'smoke':
                from stable_baselines3.common.env_checker import check_env
                check_env(env, warn=True, skip_render_check=True)
                runs = []
                for index in range(args.resets):
                    obs, _ = env.reset(seed=index)
                    before = time.perf_counter()
                    frames = []
                    for _ in range(args.steps):
                        obs, reward, terminal, truncated, info = env.step(np.array([0, -1], np.float32))
                        assert env.observation_space.contains(obs)
                        assert np.isfinite(reward)
                        frames.append(info['frame'])
                        if terminal or truncated:
                            break
                    assert all(b - a == 2 for a, b in zip(frames, frames[1:]))
                    runs.append(dict(reset=index, steps=len(frames), wall_seconds=time.perf_counter() - before,
                                     owned_actors=len(env.actors), scenario_id=env.scenario['id']))
                dump(args.out, dict(runs=runs, manifest_sha256=env.manifest['sha256']))
        finally:
            env.close()


if __name__ == '__main__':
    main()
