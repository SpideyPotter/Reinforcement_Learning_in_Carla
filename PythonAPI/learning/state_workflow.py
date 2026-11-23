"""Expert recording, BC/PPO, and evaluation for the state-based experiment.

Run from PythonAPI: ../.venv/Scripts/python.exe -m learning.state_workflow --help
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from .core import digest, dump, read_manifest
from .environment import InvalidAttempt
from .metrics import rank, summarize_episode, write_results
from .state_env import BuiltinExpert, FEATURES, StateDrivingEnv


class StatePolicy(ActorCriticPolicy):
    def __init__(self, *args, **kwargs):
        kwargs.update(net_arch=dict(pi=[128, 128], vf=[128, 128]), activation_fn=nn.Tanh,
                      log_std_init=float(np.log(.1)), ortho_init=False)
        super().__init__(*args, **kwargs)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.action_net = nn.Sequential(self.action_net, nn.Tanh())
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)


class HistoryFreeExtractor(BaseFeaturesExtractor):
    """Physically omit previous steer/pedal values; no learnable path can copy them."""
    def __init__(self, observation_space):
        if observation_space.shape[0] not in (len(FEATURES), len(FEATURES)+2, len(FEATURES)+4):
            raise ValueError('Unknown state schema for control-history removal')
        assert FEATURES[25:27] == ['previous_steer', 'previous_longitudinal']
        super().__init__(observation_space, features_dim=observation_space.shape[0]-2)

    def forward(self, observations):
        return torch.cat((observations[..., :25], observations[..., 27:]), dim=-1)


class HistoryFreeStatePolicy(StatePolicy):
    def __init__(self, *args, **kwargs):
        kwargs['features_extractor_class'] = HistoryFreeExtractor
        super().__init__(*args, **kwargs)


def make_model(env, seed, exclude_previous_controls=True):
    # This small MLP is faster on CPU, leaving the GPU free for the simulator.
    return PPO(HistoryFreeStatePolicy if exclude_previous_controls else StatePolicy, env, learning_rate=3e-5, n_steps=1024, batch_size=64,
               n_epochs=5, gamma=.99, gae_lambda=.95, clip_range=.1, target_kl=.01,
               device='cpu', seed=seed, verbose=1)


def run_scenarios(env, selected, output, model=None, record=False, model_id=None):
    if not selected:
        raise ValueError('No scenarios selected')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    existing = output / 'run.json'
    if existing.exists() and json.loads(existing.read_text()).get('complete'):
        raise FileExistsError('Completed output exists; select a new directory')
    episodes = []
    start = time.perf_counter()
    dump(existing, dict(complete=False, manifest_sha256=env.benchmark['sha256']))
    for scenario in selected:
        for attempt in range(3):
            rows, transitions, latencies = [], [], []
            try:
                obs, reset_info = env.reset(options={'scenario': scenario})
                previous_frame = reset_info['frame']
                policy = model or BuiltinExpert(env)
                while True:
                    before = time.perf_counter()
                    action, _ = policy.predict(obs, deterministic=True)
                    latencies.append((time.perf_counter() - before) * 1000)
                    next_obs, reward, terminated, truncated, info = env.step(action)
                    assert info['frame'] - previous_frame == 2, 'Unexpected simulator advancement'
                    assert env.observation_space.contains(obs) and env.observation_space.contains(next_obs)
                    if record:
                        transitions.append(dict(frame=previous_frame, next_frame=info['frame'],
                                                observation=obs.tolist(), action=np.asarray(action).tolist(),
                                                next_observation=next_obs.tolist(), reward=reward,
                                                terminated=terminated, truncated=truncated))
                    rows.append(info)
                    obs, previous_frame = next_obs, info['frame']
                    if len(rows) % 200 == 0:
                        print(f"{scenario['id']}: {info['completion']:.0%}, {info['speed_mps'] * 3.6:.1f} km/h, {info['elapsed_s']:.0f}s", flush=True)
                    if terminated or truncated:
                        break
                episode = summarize_episode(rows, scenario, model_id or ('expert' if model is None else 'policy'), latencies)
                episode.update(route_id=scenario['route_id'], split=scenario['split'])
                episodes.append(episode)
                dump(output / f"{scenario['id']}-telemetry.json", rows)
                if record:
                    dump(output / f"{scenario['id']}-transitions.json", dict(
                        manifest_sha256=env.benchmark['sha256'], features=env.benchmark.get('features', FEATURES),
                        scenario=scenario, outcome=info['outcome'], accepted=info['outcome'] == 'success', transitions=transitions))
                print(f"{scenario['id']}: {info['outcome']} ({info['completion']:.1%})", flush=True)
                write_results(output, episodes)
                break
            except InvalidAttempt as exc:
                dump(output / f"{scenario['id']}-invalid-{attempt}.json", {'error': str(exc)})
                if attempt == 2:
                    raise
    elapsed = time.perf_counter() - start
    dump(existing, dict(complete=True, manifest_sha256=env.benchmark['sha256'],
                        model=model_id or ('expert' if model is None else 'policy'),
                        scenario_ids=[s['id'] for s in selected], wall_seconds=elapsed,
                        decisions_per_second=sum(e['decisions'] for e in episodes) / elapsed))
    return episodes


def load_demonstrations(root, manifest, required_source=None, validation_routes=(), require_validation=True):
    known = {s['id']: s for s in manifest['scenarios']}
    pools = {'train': [], 'validation': []}
    seen = set()
    for path in sorted(Path(root).glob('*-transitions.json')):
        data = json.loads(path.read_text())
        scenario = data['scenario']
        if data['manifest_sha256'] != manifest['sha256'] or data['features'] != manifest.get('features', FEATURES):
            raise ValueError(f'Incompatible recording: {path}')
        if scenario != known.get(scenario['id']):
            raise ValueError('Scenario differs from frozen benchmark')
        split = 'validation' if scenario.get('route_id') in validation_routes else scenario['split']
        if scenario['split'] not in pools:
            continue  # Held-out routes NEVER enter BC or PPO.
        if not data['accepted'] or data['outcome'] != 'success' or data.get('flagged', False):
            continue
        if required_source and data.get('source', 'builtin_expert') != required_source:
            raise ValueError(f'Expected only {required_source} demonstrations, found another source in {path}')
        if scenario['id'] in seen:
            raise ValueError('Duplicate scenario recording')
        seen.add(scenario['id'])
        previous, previous_observation = None, None
        for index, r in enumerate(data['transitions']):
            if r['next_frame'] - r['frame'] != 2 or (previous is not None and r['frame'] != previous):
                raise ValueError('Non-contiguous transition sequence')
            previous = r['next_frame']
            if previous_observation is not None and not np.array_equal(previous_observation, r['observation']):
                raise ValueError('Observation continuity mismatch')
            if (r['terminated'] or r['truncated']) and index != len(data['transitions']) - 1:
                raise ValueError('Transition occurs after an episode ended')
            if len(r['observation']) != len(manifest.get('features', FEATURES)) or not np.isfinite(r['observation']).all() or not np.isfinite(r['action']).all():
                raise ValueError('Invalid observation/action')
            if len(r['action']) != (3 if manifest.get('action_mode') == 'steer_pedals_gear' else 2):
                raise ValueError('Wrong action shape for this benchmark')
            previous_observation = r['next_observation']
            pools[split].append(r)
    if require_validation and not all(pools.values()):
        raise ValueError('Collect and keep successful demonstrations on both training and validation routes first')
    return pools


def train_bc(env, root, output, epochs=50, seed=0, source=None, prepared_pools=None, provenance=None, exclude_previous_controls=True):
    pools = prepared_pools if prepared_pools is not None else load_demonstrations(root, env.benchmark, required_source=source)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    if provenance is not None:
        dump(output / 'dataset-provenance.json', provenance)
    model = make_model(env, seed, exclude_previous_controls)
    train_obs = torch.tensor([r['observation'] for r in pools['train']], dtype=torch.float32)
    train_actions = torch.tensor([r['action'] for r in pools['train']], dtype=torch.float32)
    val_obs = torch.tensor([r['observation'] for r in pools['validation']], dtype=torch.float32)
    val_actions = torch.tensor([r['action'] for r in pools['validation']], dtype=torch.float32)
    optimizer = torch.optim.Adam(list(model.policy.mlp_extractor.policy_net.parameters()) + list(model.policy.action_net.parameters()), lr=1e-4)
    categories = ['brake' if a[1] < -.05 else ('turn' if abs(a[0]) > .1 else 'ordinary') for a in train_actions]
    counts = Counter(categories)
    weights = torch.tensor([1 / counts[c] for c in categories], dtype=torch.float32)
    best_loss, stale, best_rank = float('inf'), 0, (-1, -1, -999)
    history = []
    validation = [s for s in env.benchmark['scenarios'] if s['split'] == 'validation']
    for epoch in range(epochs):
        model.policy.set_training_mode(True)
        indices = torch.multinomial(weights, len(weights), replacement=True)
        for batch in indices.split(64):
            predicted = model.policy.get_distribution(train_obs[batch]).distribution.mean
            loss = ((predicted - train_actions[batch]) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.policy.set_training_mode(False)
        with torch.no_grad():
            predicted = model.policy.get_distribution(val_obs).distribution.mean
            mse = float(((predicted - val_actions) ** 2).mean())
            mae = torch.abs(predicted - val_actions).mean(0).tolist()
        stale = 0 if mse < best_loss else stale + 1
        best_loss = min(mse, best_loss)
        history.append(dict(epoch=epoch + 1, mse=mse, action_mae=mae))
        print(f'BC epoch {epoch + 1}: val MSE={mse:.5f}', flush=True)
        if (epoch + 1) % 5 == 0 or stale >= 8 or epoch + 1 == epochs:
            episodes = run_scenarios(env, validation, output / f'validation-{epoch + 1}', model)
            if rank(episodes) > best_rank:
                best_rank = rank(episodes)
                model.save(output / 'best.zip')
        model.save(output / 'last.zip')
        torch.save({'policy': model.policy.state_dict(), 'optimizer': optimizer.state_dict(), 'epoch': epoch + 1}, output / 'optimizer.pt')
        dump(output / 'training.json', dict(manifest_sha256=env.benchmark['sha256'], features=env.benchmark.get('features', FEATURES),
             exclude_previous_controls=exclude_previous_controls,
             removed_policy_features=['previous_steer','previous_longitudinal'] if exclude_previous_controls else [],
             demonstration_source=source or 'unspecified', demonstration_directory=str(Path(root).resolve()),
             seed=seed, history=history, selected_rank=list(best_rank), training_samples=len(train_obs), validation_samples=len(val_obs)))
        if stale >= 8:
            break


def train_rl(env, output, bc=None, seed=0, steps=200000, resume=False):
    from .training import ValidationCallback
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    previous = None
    if resume:
        previous = json.loads((output / 'state.json').read_text())
        if previous['manifest_sha256'] != env.benchmark['sha256']:
            raise ValueError('Resume benchmark mismatch')
        model = PPO.load(output / 'last.zip', env=env, device='cpu')
    else:
        if (output / 'last.zip').exists():
            raise FileExistsError('Use --resume or a new output folder')
        history_free = bool(json.loads((Path(bc).parent / 'training.json').read_text()).get('exclude_previous_controls', False)) if bc else True
        model = make_model(env, seed, history_free)
        if bc:
            source_meta = json.loads((Path(bc).parent / 'training.json').read_text())
            if source_meta['manifest_sha256'] != env.benchmark['sha256']:
                raise ValueError('BC benchmark mismatch')
            source = PPO.load(bc, device='cpu')
            model.policy.mlp_extractor.policy_net.load_state_dict(source.policy.mlp_extractor.policy_net.state_dict())
            model.policy.action_net.load_state_dict(source.policy.action_net.state_dict())
            observation, _ = env.reset(seed=seed)
            np.testing.assert_allclose(source.predict(observation, deterministic=True)[0], model.predict(observation, deterministic=True)[0], atol=1e-6)
        baseline = run_scenarios(env, [s for s in env.benchmark['scenarios'] if s['split'] == 'validation'], output / 'validation-0', model)
        previous = dict(best=list(rank(baseline)), next_eval=10000)
        model.save(output / 'best.zip')
        dump(output / 'training.json', dict(manifest_sha256=env.benchmark['sha256'], features=env.benchmark.get('features', FEATURES), seed=seed,
             initialization=str(bc) if bc else 'scratch', exclude_previous_controls=history_free))
    callback = ValidationCallback(env, output, env.benchmark, previous)
    started, before = time.perf_counter(), model.num_timesteps
    try:
        model.learn(max(0, steps - before), callback=callback, reset_num_timesteps=False)
    finally:
        model.save(output / 'last.zip')
        dump(output / 'state.json', dict(manifest_sha256=env.benchmark['sha256'], timesteps=model.num_timesteps,
             next_eval=callback.next_eval, best=list(callback.best)))
        dump(output / 'compute.json', dict(wall_seconds=time.perf_counter() - started, decisions=model.num_timesteps - before))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', default='learning/artifacts/state/benchmark.json')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=2000)
    sub = parser.add_subparsers(dest='command', required=True)
    freeze = sub.add_parser('freeze')
    freeze.add_argument('--npcs', type=int, default=0)
    for name in ('expert', 'evaluate'):
        command = sub.add_parser(name)
        command.add_argument('--out', required=True)
        command.add_argument('--pool', choices=['train', 'validation', 'evaluation', 'development'], default='train' if name == 'expert' else 'evaluation')
        command.add_argument('--limit', type=int)
        command.add_argument('--scenario', help='Run one exact scenario ID from the chosen pool')
        if name == 'evaluate':
            command.add_argument('--model', required=True)
    bc = sub.add_parser('train-bc')
    bc.add_argument('--data', required=True)
    bc.add_argument('--out', required=True)
    bc.add_argument('--epochs', type=int, default=50)
    bc.add_argument('--seed', type=int, default=0)
    bc.add_argument('--source', choices=['human_ps4', 'human_sim', 'builtin_expert'], help='Reject accepted demonstrations from any other source')
    rl = sub.add_parser('train-rl')
    rl.add_argument('--bc', help='Omit to train PPO from scratch')
    rl.add_argument('--out', required=True)
    rl.add_argument('--steps', type=int, default=200000)
    rl.add_argument('--seed', type=int, default=0)
    rl.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.command == 'freeze':
        import carla
        from .state_benchmark import freeze_state
        client = carla.Client(args.host, args.port)
        client.set_timeout(120)
        result = freeze_state(client, args.manifest, args.npcs)
        print(f"Frozen {len(result['routes'])} Town02 routes in {args.manifest}")
        return
    env = StateDrivingEnv(args.manifest, args.host, args.port)
    try:
        if args.command in ('expert', 'evaluate'):
            selected = [s for s in env.benchmark['scenarios'] if s['split'] == args.pool or (args.pool == 'development' and s['split'] in ('train', 'validation'))]
            if args.scenario:
                selected = [s for s in selected if s['id'] == args.scenario]
            if args.limit:
                selected = selected[:args.limit]
            model = None
            if args.command == 'evaluate':
                meta = json.loads((Path(args.model).parent / 'training.json').read_text())
                if meta['manifest_sha256'] != env.benchmark['sha256']:
                    raise ValueError('Model benchmark mismatch')
                model = PPO.load(args.model, device='cpu')
            run_scenarios(env, selected, args.out, model, record=args.command == 'expert',
                          model_id=str(Path(args.model).resolve()) if model else 'CARLA BasicAgent')
        elif args.command == 'train-bc':
            train_bc(env, args.data, args.out, args.epochs, args.seed, args.source)
        else:
            train_rl(env, args.out, args.bc, args.seed, args.steps, args.resume)
    finally:
        env.close()


if __name__ == '__main__':
    main()
