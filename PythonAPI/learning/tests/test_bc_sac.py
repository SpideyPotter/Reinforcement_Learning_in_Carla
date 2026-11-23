import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
from stable_baselines3 import SAC
from learning.bc_sac import SpaceOnly,make_sac,prefill,warm_critic,terminal_flags,valid_forward


class Toy(SpaceOnly):
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed);self.n=0
        return np.zeros(29,np.float32),{}
    def step(self,action):
        self.n+=1
        return np.zeros(29,np.float32),-float(np.square(action).sum()),False,self.n==4,{}


class BCSACTests(unittest.TestCase):
    def arrays(self):
        x=np.zeros((16,29),np.float32)
        return dict(observations=x,next_observations=x.copy(),actions=np.zeros((16,2),np.float32),
                    rewards=np.ones(16,np.float32),dones=np.array([True,True]+[False]*14),timeouts=np.array([False,True]+[False]*14))

    def test_terminal_failure_does_not_bootstrap_but_abort_and_timeout_do(self):
        self.assertEqual(terminal_flags(dict(terminated=True,truncated=False),True,'collision'),(True,False))
        self.assertEqual(terminal_flags(dict(terminated=False,truncated=True),True,'timeout'),(True,True))
        self.assertEqual(terminal_flags(dict(terminated=False,truncated=False),True,'aborted'),(True,True))
        self.assertEqual(terminal_flags(dict(terminated=False,truncated=False),False,'collision'),(False,False))
        row=dict(action=[0,.1,1],observation=[0.]*29,next_observation=[0.]*29)
        self.assertTrue(valid_forward(row));row['next_observation'][28]=1
        self.assertFalse(valid_forward(row))

    def test_prefill_warmup_actor_is_preserved_and_online_step_count_is_separate(self):
        torch.set_num_threads(2);model=make_sac(Toy(),buffer_size=128)
        model.batch_size=8
        self.assertEqual(prefill(model,self.arrays()),16)
        self.assertEqual(model.num_timesteps,0)
        self.assertEqual(model.replay_buffer.timeouts[0,0],0)
        self.assertEqual(model.replay_buffer.timeouts[1,0],1)
        before={k:v.clone() for k,v in model.actor.state_dict().items()}
        self.assertTrue(np.isfinite(warm_critic(model,4)))
        for k,v in model.actor.state_dict().items():self.assertTrue(torch.equal(v,before[k]))
        model.learn(16)
        self.assertEqual(model.num_timesteps,16);self.assertEqual(model.replay_buffer.size(),32)
        x=torch.zeros(2,29,requires_grad=True);model.actor(x,deterministic=True).sum().backward()
        self.assertTrue(torch.equal(x.grad[:,25:27],torch.zeros(2,2)))
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'model.zip';model.save(path);loaded=SAC.load(path,device='cpu')
            np.testing.assert_array_equal(model.predict(np.zeros(29,np.float32),deterministic=True)[0],loaded.predict(np.zeros(29,np.float32),deterministic=True)[0])
