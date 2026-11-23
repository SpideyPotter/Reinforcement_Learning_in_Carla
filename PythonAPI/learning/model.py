"""Identical bounded-mean actor for behavioral cloning and PPO."""
import math

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from stable_baselines3 import PPO
from stable_baselines3.common.policies import MultiInputActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from .environment import observation_space


class CameraFeatures(BaseFeaturesExtractor):
    def __init__(self, observation_space):
        super().__init__(observation_space, features_dim=256 + observation_space['state'].shape[0])
        self.visual = nn.Sequential(nn.Conv2d(6, 32, 8, 4), nn.ReLU(),
                                    nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
                                    nn.Conv2d(64, 64, 3, 2), nn.ReLU(),
                                    nn.AdaptiveAvgPool2d((3, 5)), nn.Flatten(),
                                    nn.Linear(64 * 3 * 5, 256), nn.ReLU())

    def forward(self, observations):
        return torch.cat([self.visual(observations['image']), observations['state']], dim=1)


class DrivingPolicy(MultiInputActorCriticPolicy):
    def __init__(self, *args, **kwargs):
        kwargs.update(features_extractor_class=CameraFeatures,
                      net_arch=dict(pi=[128, 128], vf=[128, 128]),
                      activation_fn=nn.ReLU, log_std_init=math.log(.1), ortho_init=False)
        super().__init__(*args, **kwargs)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        # Bound the Gaussian mean for BOTH BC and PPO. PPO samples are clipped by
        # SB3's Box-action path, and log probabilities use the original samples.
        self.action_net = nn.Sequential(self.action_net, nn.Tanh())
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)


class SpaceOnlyEnv(gym.Env):
    """Construct/load a policy without opening a simulator connection."""
    observation_space = observation_space()
    action_space = gym.spaces.Box(-1, 1, (2,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return {'image': np.zeros((6, 180, 320), np.uint8), 'state': np.zeros(7, np.float32)}, {}

    def step(self, action):
        raise RuntimeError('SpaceOnlyEnv must never collect rollouts')


def make_ppo(env=None, seed=0, device='auto'):
    return PPO(DrivingPolicy, env or SpaceOnlyEnv(), learning_rate=3e-5, n_steps=1024,
               batch_size=64, n_epochs=5, gamma=.99, gae_lambda=.95, clip_range=.1,
               target_kl=.01, ent_coef=0.0, seed=seed, device=device, verbose=1)


def transfer_actor(source, target, observation):
    for name in ('features_extractor', 'action_net'):
        getattr(target.policy, name).load_state_dict(getattr(source.policy, name).state_dict())
    target.policy.mlp_extractor.policy_net.load_state_dict(source.policy.mlp_extractor.policy_net.state_dict())
    with torch.no_grad():
        target.policy.log_std.fill_(math.log(.1))
    source.policy.set_training_mode(False)
    target.policy.set_training_mode(False)
    before = source.predict(observation, deterministic=True)[0]
    after = target.predict(observation, deterministic=True)[0]
    if not np.allclose(before, after, atol=1e-6):
        raise AssertionError('IL→PPO transfer changed deterministic actions')
    for parameter in target.policy.features_extractor.visual.parameters():
        parameter.requires_grad_(False)
    return float(np.max(np.abs(before - after)))
