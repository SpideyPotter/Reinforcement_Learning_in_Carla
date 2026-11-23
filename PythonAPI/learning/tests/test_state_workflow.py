import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
import torch

from learning.core import dump
from learning.state_env import FEATURES, StateDrivingEnv, ego_coordinates, state_space
from learning.state_workflow import StatePolicy, load_demonstrations


class StateTests(unittest.TestCase):
    def test_ego_frame_and_schema(self):
        self.assertEqual(len(FEATURES), 27)
        np.testing.assert_allclose(ego_coordinates([0, 10, 0], 90), [10, 0], atol=1e-6)
        self.assertTrue(state_space().contains(np.zeros(27, np.float32)))

    def test_observation_action_continuity_and_holdout_exclusion(self):
        scenarios = [dict(id=s, split=s) for s in ['train', 'validation', 'evaluation']]
        manifest = {'sha256': 'test', 'scenarios': scenarios}
        with tempfile.TemporaryDirectory() as tmp:
            for scenario in scenarios:
                transition = dict(frame=10, next_frame=12, observation=[0.] * 27,
                                  next_observation=[.1] * 27, action=[0., .5],
                                  terminated=True, truncated=False)
                dump(Path(tmp) / f"{scenario['id']}-transitions.json",
                     dict(manifest_sha256='test', features=FEATURES, scenario=scenario,
                          accepted=True, outcome='success', transitions=[transition]))
            pools = load_demonstrations(tmp, manifest)
            self.assertEqual(set(pools), {'train', 'validation'})
            self.assertEqual(len(pools['train']), 1)
            path = Path(tmp) / 'train-transitions.json'
            bad = json.loads(path.read_text())
            bad['transitions'][0]['next_frame'] = 13
            dump(path, bad)
            with self.assertRaises(ValueError):
                load_demonstrations(tmp, manifest)

    def test_state_policy_bc_ppo_transfer_and_optimization(self):
        torch.set_num_threads(2)
        class Toy(gym.Env):
            observation_space = state_space()
            action_space = gym.spaces.Box(-1, 1, (2,), np.float32)
            def reset(self, *, seed=None, options=None):
                super().reset(seed=seed)
                self.count = 0
                return np.zeros(27, np.float32), {}
            def step(self, action):
                self.count += 1
                return np.zeros(27, np.float32), -float(np.sum(action ** 2)), False, self.count == 4, {}
        source = PPO(StatePolicy, Toy(), n_steps=8, batch_size=4, n_epochs=1, device='cpu', seed=1)
        target = PPO(StatePolicy, Toy(), n_steps=8, batch_size=4, n_epochs=1, device='cpu', seed=2)
        target.policy.mlp_extractor.policy_net.load_state_dict(source.policy.mlp_extractor.policy_net.state_dict())
        target.policy.action_net.load_state_dict(source.policy.action_net.state_dict())
        obs = np.zeros(27, np.float32)
        np.testing.assert_allclose(source.predict(obs, deterministic=True)[0], target.predict(obs, deterministic=True)[0], atol=1e-6)
        self.assertFalse(torch.equal(source.policy.value_net.weight, target.policy.value_net.weight))
        target.learn(16)
        self.assertTrue(np.isfinite(target.predict(obs, deterministic=True)[0]).all())

    def test_abrupt_acceleration_receives_comfort_penalty(self):
        env = StateDrivingEnv.__new__(StateDrivingEnv)
        env.previous_speed = 0.0
        env.filtered_acceleration = 0.0
        with patch('learning.environment.DrivingEnv.step', return_value=(np.zeros(27), 1.0, False, False, {'speed_mps': 1.0})):
            _, abrupt_reward, _, _, abrupt = env.step([0, .5])
        env.previous_speed, env.filtered_acceleration = 1.0, 0.0
        with patch('learning.environment.DrivingEnv.step', return_value=(np.zeros(27), 1.0, False, False, {'speed_mps': 1.0})):
            _, smooth_reward, _, _, smooth = env.step([0, .5])
        self.assertLess(abrupt_reward, smooth_reward)
        self.assertGreater(abrupt['jerk_penalty'], 0)
        self.assertEqual(smooth['jerk_penalty'], 0)


if __name__ == '__main__':
    unittest.main()
