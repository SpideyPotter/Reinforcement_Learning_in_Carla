"""Behavioral cloning and resumable PPO with isolated validation scenarios."""
from collections import Counter
import json
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image, ImageEnhance
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from .core import digest, dump
from .evaluation import evaluate
from .metrics import rank
from .model import make_ppo, transfer_actor


class Demonstrations(Dataset):
    def __init__(self, index, split, augment=False):
        self.samples = [s for s in index['samples'] if s['split'] == split]
        self.augment = augment
        if not self.samples:
            raise ValueError(f'Empty {split} dataset')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        brightness = random.uniform(.9, 1.1) if self.augment else 1
        contrast = random.uniform(.9, 1.1) if self.augment else 1
        images = []
        for key in ('previous', 'current'):
            with Image.open(sample[key]) as source:
                image = source.convert('RGB')
                if image.size != (320, 180):
                    raise ValueError('Unexpected image dimensions; regenerate dataset using shared camera configuration')
                image = ImageEnhance.Contrast(ImageEnhance.Brightness(image).enhance(brightness)).enhance(contrast)
                images.append(np.asarray(image).transpose(2, 0, 1).copy())
        return dict(image=np.concatenate(images), state=np.array(sample['state'], np.float32)), np.array(sample['action'], np.float32)


def prediction(policy, obs):
    return policy.get_distribution(obs).distribution.mean


def offline_metrics(model, loader):
    predictions, targets = [], []
    model.policy.set_training_mode(False)
    with torch.no_grad():
        for obs, action in loader:
            obs = {k: v.to(model.device) for k, v in obs.items()}
            predictions.append(prediction(model.policy, obs).cpu().numpy())
            targets.append(action.numpy())
    predicted, expected = np.concatenate(predictions), np.concatenate(targets)
    result = dict(mse=float(np.mean((predicted - expected) ** 2)))
    for label, mask in [('all', np.ones(len(expected), bool)), ('turn', np.abs(expected[:, 0]) > .1),
                         ('brake', expected[:, 1] < -.05)]:
        p, y = predicted[mask], expected[mask]
        if not len(y):
            result[label] = {'samples': 0}
            continue
        tp = int(np.sum((p[:, 1] < -.05) & (y[:, 1] < -.05)))
        positives, actual = int(np.sum(p[:, 1] < -.05)), int(np.sum(y[:, 1] < -.05))
        result[label] = dict(samples=len(y), steering_mae=float(np.abs(p[:, 0] - y[:, 0]).mean()),
                             longitudinal_mae=float(np.abs(p[:, 1] - y[:, 1]).mean()),
                             brake_precision=tp / positives if positives else None,
                             brake_recall=tp / actual if actual else None)
    return result


def train_bc(env, index_path, output, seed=0, epochs=50, device='auto', resume=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    index = json.loads(Path(index_path).read_text())
    if index['manifest_sha256'] != env.manifest['sha256']:
        raise ValueError('Dataset and simulator manifests differ')
    split_counts = Counter(e['split'] for e in index['episodes'])
    if split_counts['train'] < 40 or split_counts['val'] < 10 or split_counts['test'] < 10:
        raise ValueError('Primary experiment requires at least 40 training, 10 validation, and 10 test demonstrations')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = make_ppo(seed=seed, device=device)
    dataset = Demonstrations(index, 'train', True)
    validation = DataLoader(Demonstrations(index, 'val'), batch_size=64)
    counts = Counter(s['category'] for s in dataset.samples)
    sampler = WeightedRandomSampler([1 / counts[s['category']] for s in dataset.samples], len(dataset), replacement=True)
    loader = DataLoader(dataset, batch_size=64, sampler=sampler, num_workers=0)
    parameters = (list(model.policy.features_extractor.parameters())
                  + list(model.policy.mlp_extractor.policy_net.parameters()) + list(model.policy.action_net.parameters()))
    optimizer = torch.optim.Adam(parameters, lr=1e-4)
    first_epoch, best_loss, stale, best_rank = 0, float('inf'), 0, (-1, -1, -999)
    history = []
    if resume:
        state = torch.load(output / 'resume.pt', map_location=model.device, weights_only=False)
        if state['manifest_sha256'] != env.manifest['sha256']:
            raise ValueError('Resume manifest differs')
        if state['dataset_sha256'] != digest(index):
            raise ValueError('Dataset changed; start a new BC run instead of resuming')
        model.policy.load_state_dict(state['policy'])
        optimizer.load_state_dict(state['optimizer'])
        first_epoch, best_loss, stale = state['epoch'], state['best_loss'], state['stale']
        best_rank, history = tuple(state['best_rank']), state['history']
        random.setstate(state['random_state'])
        np.random.set_state(state['numpy_state'])
        torch.set_rng_state(state['torch_state'].cpu())
    elif (output / 'resume.pt').exists():
        raise FileExistsError('Training output already exists; use --resume or a new directory')
    start = time.perf_counter()
    scenarios = [s for s in env.manifest['scenarios'] if s['split'] == 'validation']
    for epoch in range(first_epoch, epochs):
        model.policy.set_training_mode(True)
        for obs, actions in loader:
            obs = {k: v.to(model.device) for k, v in obs.items()}
            actions = actions.to(model.device)
            loss = torch.mean((prediction(model.policy, obs) - actions) ** 2)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1)
            optimizer.step()
        metrics = offline_metrics(model, validation)
        stale = 0 if metrics['mse'] < best_loss else stale + 1
        best_loss = min(best_loss, metrics['mse'])
        history.append(dict(epoch=epoch + 1, validation=metrics))
        print(f"BC epoch {epoch + 1}: validation MSE {metrics['mse']:.6f}", flush=True)
        if (epoch + 1) % 5 == 0 or stale >= 8 or epoch + 1 == epochs:
            episodes = evaluate(env, model, scenarios, output / f'validation-{epoch + 1:03d}', f'bc-epoch-{epoch + 1}')
            score = rank(episodes)
            if score > best_rank:
                best_rank = score
                model.save(output / 'best.zip')
                dump(output / 'selection.json', dict(epoch=epoch + 1, rank=list(score),
                     manifest_sha256=env.manifest['sha256'], recovery_required=score[0] < .7,
                     dataset_sha256=digest(index), recovery_episodes=sum(e['scenario_id'].startswith('recovery-') for e in index['episodes']),
                     instruction='Collect 20 recovery episodes and retrain once if recovery_required is true.'))
        model.save(output / 'last.zip')
        torch.save(dict(policy=model.policy.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch + 1,
                        best_loss=best_loss, stale=stale, best_rank=best_rank, history=history,
                        manifest_sha256=env.manifest['sha256'], random_state=random.getstate(),
                        dataset_sha256=digest(index),
                        numpy_state=np.random.get_state(), torch_state=torch.get_rng_state()), output / 'resume.pt')
        dump(output / 'history.json', history)
        if stale >= 8:
            break
    dump(output / 'compute.json', dict(wall_seconds=time.perf_counter() - start,
         device=str(model.device), peak_vram_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0))


class ValidationCallback(BaseCallback):
    def __init__(self, env, output, manifest, previous=None):
        super().__init__()
        self.env, self.output, self.manifest = env, Path(output), manifest
        self.next_eval = (previous or {}).get('next_eval', 10000)
        self.best = tuple((previous or {}).get('best', [-1, -1, -999]))
        self.scenarios = [s for s in manifest['scenarios'] if s['split'] == 'validation']

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        self.model.save(self.output / 'last.zip')
        if self.num_timesteps >= self.next_eval:
            episodes = evaluate(self.env, self.model, self.scenarios,
                                self.output / f'validation-{self.num_timesteps}', f'ppo-{self.num_timesteps}')
            score = rank(episodes)
            if score > self.best:
                self.best = score
                self.model.save(self.output / 'best.zip')
            self.next_eval = (self.num_timesteps // 10000 + 1) * 10000
            # Validation uses the SAME CARLA instance and destroys rollout actors.
            # Clear rollout continuation state so no stale observation is reused.
            self.model._last_obs = self.model.env.reset()
            self.model._last_episode_starts = np.ones((self.model.n_envs,), dtype=bool)
        dump(self.output / 'state.json', dict(next_eval=self.next_eval, best=list(self.best),
             manifest_sha256=self.manifest['sha256'], timesteps=self.num_timesteps))


def train_rl(env, bc_path, output, seed=0, steps=200000, device='auto', resume=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    previous = None
    if resume:
        previous = json.loads((output / 'state.json').read_text())
        if previous['manifest_sha256'] != env.manifest['sha256']:
            raise ValueError('Resume manifest differs')
        model = PPO.load(output / 'last.zip', env=env, device=device)
        for p in model.policy.features_extractor.visual.parameters():
            p.requires_grad_(False)
    else:
        if (output / 'last.zip').exists():
            raise FileExistsError('Use --resume or a new output directory')
        selection = json.loads((Path(bc_path).parent / 'selection.json').read_text())
        if selection['manifest_sha256'] != env.manifest['sha256']:
            raise ValueError('IL checkpoint is from a different benchmark')
        if selection['recovery_required']:
            raise ValueError('IL validation success is below 70%; collect recovery demonstrations and retrain before RL.')
        source = PPO.load(bc_path, device=device)
        model = make_ppo(env, seed, device)
        observation, _ = env.reset(seed=seed)
        error = transfer_actor(source, model, observation)
        dump(output / 'transfer.json', dict(max_action_error=error, source=str(Path(bc_path).resolve()),
             seed=seed, manifest_sha256=env.manifest['sha256'], visual_encoder_frozen=True))
        model.save(output / 'initial.zip')
        model.save(output / 'best.zip')
        baseline = evaluate(env, model, [s for s in env.manifest['scenarios'] if s['split'] == 'validation'],
                            output / 'validation-0', 'ppo-initial')
        previous = dict(best=list(rank(baseline)), next_eval=10000)
    callback = ValidationCallback(env, output, env.manifest, previous)
    started, before = time.perf_counter(), model.num_timesteps
    try:
        model.learn(total_timesteps=max(0, steps - before), callback=callback, reset_num_timesteps=False)
    finally:
        model.save(output / 'last.zip')
        dump(output / 'state.json', dict(next_eval=callback.next_eval, best=list(callback.best),
             manifest_sha256=env.manifest['sha256'], timesteps=model.num_timesteps))
        duration = time.perf_counter() - started
        dump(output / 'compute.json', dict(wall_seconds=duration, decisions=model.num_timesteps - before,
             decisions_per_wall_second=(model.num_timesteps - before) / max(duration, 1e-9),
             peak_vram_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
             seed=seed, device=str(model.device)))
