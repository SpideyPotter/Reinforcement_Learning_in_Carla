import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import gymnasium as gym
from stable_baselines3 import PPO

from learning.core import digest, dump, scenarios
from learning.data import Recorder, build_index, review
from learning.model import DrivingPolicy, SpaceOnlyEnv, make_ppo, transfer_actor
from learning.training import prediction


def observation(value):
    return dict(image=np.full((6, 180, 320), value, np.uint8), state=np.array([.2, 1, 0, 0, 0, 0, 0], np.float32))


class DataTests(unittest.TestCase):
    def test_pre_action_alignment_and_split_isolation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = {'scenarios': scenarios()}
            manifest['sha256'] = digest(manifest)
            dump(root / 'manifest.json', manifest)
            for split in ('train', 'val', 'test'):
                scenario = next(s for s in scenarios() if s['split'] == split)
                recorder = Recorder(root / 'demos' / split, manifest['sha256'], scenario, observation(10))
                recorder.append([.25, -.5], observation(20), {'collision': False}, False)
                recorder.append([-.25, .5], observation(30), {'collision': False}, False)
                recorder.close('success')
                review(root / 'demos' / split, True)
            result = build_index(root / 'demos', root / 'manifest.json', root / 'index.json')
            self.assertEqual(len(result['samples']), 6)
            from learning.training import Demonstrations
            data = Demonstrations(result, 'train')
            obs, action = data[0]
            self.assertTrue((obs['image'] == 10).all())
            np.testing.assert_allclose(action, [.25, -.5])
            obs, _ = data[1]
            self.assertTrue((obs['image'][:3] == 10).all())
            self.assertTrue((obs['image'][3:] == 20).all())
            self.assertEqual({s['split'] for s in result['samples']}, {'train', 'val', 'test'})

    def test_review_rejects_unsuccessful_attempt(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = Recorder(Path(directory) / 'episode', 'hash', scenarios()[0], observation(0))
            recorder.close('collision')
            with self.assertRaises(ValueError):
                review(Path(directory) / 'episode', True)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_actor_transfer_serialization_and_bc_gradients(self):
        source = make_ppo(seed=1, device='cpu')
        obs = observation(80)
        tensors, _ = source.policy.obs_to_tensor(obs)
        optimizer = torch.optim.Adam(source.policy.parameters(), lr=1e-3)
        before = source.predict(obs, deterministic=True)[0]
        for _ in range(2):
            loss = ((prediction(source.policy, tensors) - torch.tensor([[.4, -.3]])) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        after = source.predict(obs, deterministic=True)[0]
        self.assertFalse(np.allclose(before, after))
        self.assertTrue((np.abs(after) <= 1).all())
        target = make_ppo(seed=2, device='cpu')
        self.assertLessEqual(transfer_actor(source, target, obs), 1e-6)
        self.assertFalse(any(p.requires_grad for p in target.policy.features_extractor.visual.parameters()))
        self.assertFalse(torch.equal(source.policy.value_net.weight, target.policy.value_net.weight))
        with tempfile.TemporaryDirectory() as directory:
            target.save(Path(directory) / 'model.zip')
            loaded = PPO.load(Path(directory) / 'model.zip', device='cpu')
            np.testing.assert_allclose(loaded.predict(obs, deterministic=True)[0], after, atol=1e-6)

    def test_ppo_updates_actor_with_frozen_encoder(self):
        class ToyEpisode(SpaceOnlyEnv):
            def reset(self, *, seed=None, options=None):
                super().reset(seed=seed)
                self.steps = 0
                return observation(80), {}

            def step(self, action):
                self.steps += 1
                return observation(80), float(-np.sum((action - [.4, -.2]) ** 2)), False, self.steps == 4, {}

        model = PPO(DrivingPolicy, ToyEpisode(), n_steps=8, batch_size=4, n_epochs=1,
                    learning_rate=1e-3, device='cpu', seed=3)
        for parameter in model.policy.features_extractor.visual.parameters():
            parameter.requires_grad_(False)
        encoder = {k: v.clone() for k, v in model.policy.features_extractor.state_dict().items()}
        actor_before = model.policy.action_net[0].weight.detach().clone()
        model.learn(16)
        self.assertFalse(torch.equal(actor_before, model.policy.action_net[0].weight))
        for key, value in model.policy.features_extractor.state_dict().items():
            self.assertTrue(torch.equal(encoder[key], value))


if __name__ == '__main__':
    unittest.main()
