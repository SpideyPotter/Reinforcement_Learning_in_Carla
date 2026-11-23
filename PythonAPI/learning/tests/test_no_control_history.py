import tempfile
import unittest
from pathlib import Path
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from learning.state_workflow import HistoryFreeStatePolicy


class Toy(gym.Env):
    observation_space=gym.spaces.Box(-1,1,(29,),np.float32)
    action_space=gym.spaces.Box(-1,1,(3,),np.float32)
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed);self.count=0
        return np.zeros(29,np.float32),{}
    def step(self,action):
        self.count+=1
        return np.zeros(29,np.float32),-float(np.sum(action**2)),False,self.count==4,{}


class NoControlHistoryTests(unittest.TestCase):
    def model(self,seed):
        torch.set_num_threads(2)
        return PPO(HistoryFreeStatePolicy,Toy(),n_steps=8,batch_size=4,n_epochs=1,device='cpu',seed=seed)
    def test_previous_controls_have_zero_effect_and_zero_gradient(self):
        model=self.model(1)
        base=np.linspace(-.5,.5,29,dtype=np.float32)
        variants=np.repeat(base[None,:],4,axis=0)
        variants[:,25:27]=[[-1,-1],[0,0],[1,1],[.7,-.7]]
        actions=np.stack([model.predict(row,deterministic=True)[0] for row in variants])
        features=model.policy.features_extractor(torch.tensor(variants))
        self.assertTrue(torch.equal(features,features[:1].repeat(4,1)))
        np.testing.assert_array_equal(actions,np.repeat(actions[:1],4,axis=0))
        obs=torch.tensor(variants,requires_grad=True)
        model.policy.get_distribution(obs).distribution.mean.sum().backward()
        self.assertTrue(torch.equal(obs.grad[:,25:27],torch.zeros_like(obs.grad[:,25:27])))
        self.assertEqual(model.policy.features_extractor.features_dim,27)
    def test_transfer_serialization_and_ppo_keep_history_removed(self):
        source,target=self.model(1),self.model(2)
        target.policy.mlp_extractor.policy_net.load_state_dict(source.policy.mlp_extractor.policy_net.state_dict())
        target.policy.action_net.load_state_dict(source.policy.action_net.state_dict())
        obs=np.zeros(29,np.float32)
        np.testing.assert_array_equal(source.predict(obs,deterministic=True)[0],target.predict(obs,deterministic=True)[0])
        self.assertFalse(torch.equal(source.policy.value_net.weight,target.policy.value_net.weight))
        target.learn(16)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'model.zip';target.save(path);restored=PPO.load(path,device='cpu')
            changed=obs.copy();changed[25:27]=[1,-1]
            np.testing.assert_array_equal(restored.predict(obs,deterministic=True)[0],restored.predict(changed,deterministic=True)[0])
