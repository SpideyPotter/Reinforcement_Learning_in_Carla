import tempfile
import unittest
from pathlib import Path
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from learning.direct_model import DirectPolicy,DirectBranchedPolicy,FinalDirectPolicy,ActuatorDistribution,mirror_samples,DirectEnv,derived_manifest
from unittest.mock import patch
from types import SimpleNamespace
from learning.environment import DrivingEnv,InvalidAttempt
from learning.signal_features import upcoming_signal
from learning.anchored_ppo import AnchoredPPO


class Toy(gym.Env):
    observation_space=gym.spaces.Box(-1,1,(29,),np.float32)
    action_space=gym.spaces.Box(np.array([-1,0,0],np.float32),np.ones(3,np.float32))
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed);self.n=0
        return np.zeros(self.observation_space.shape,np.float32),{}
    def step(self,action):
        assert self.action_space.contains(action)
        self.n+=1
        return np.zeros(self.observation_space.shape,np.float32),-float(np.sum(action**2)),False,self.n==4,{}


class DirectTests(unittest.TestCase):
    def test_anchored_ppo_updates_actor_keeps_reference_fixed_and_saves_inference(self):
        class MotionToy(Toy):observation_space=gym.spaces.Box(-1,1,(31,),np.float32)
        torch.set_num_threads(2)
        model=AnchoredPPO(FinalDirectPolicy,MotionToy(),n_steps=8,batch_size=4,n_epochs=1,device='cpu',seed=3)
        x=torch.zeros(16,31);y=torch.zeros(16,3);w=torch.ones(16)
        model.set_imitation_anchor(model.policy,x,y,w)
        before={k:v.clone() for k,v in model._bc_reference.state_dict().items()}
        model.learn(16)
        self.assertEqual(model.anchor_updates,40)
        for k,v in model._bc_reference.state_dict().items():self.assertTrue(torch.equal(v,before[k]))
        self.assertTrue(all(np.isfinite(v) for v in model.last_anchor_stats.values()))
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'model.zip';model.save(path);loaded=PPO.load(path,device='cpu')
            self.assertFalse(hasattr(loaded,'_bc_reference'))
            np.testing.assert_array_equal(model.predict(np.zeros(31,np.float32),deterministic=True)[0],loaded.predict(np.zeros(31,np.float32),deterministic=True)[0])
    def test_curriculum_never_uses_validation_or_evaluation_routes(self):
        from learning.core import read_manifest
        source=read_manifest('learning/artifacts/activities/benchmark-parking.json')
        with tempfile.TemporaryDirectory() as directory:
            derived=derived_manifest('learning/artifacts/activities/benchmark-parking.json',Path(directory)/'manifest.json')
        original_train={r['id'] for r in source['routes'] if r['split']=='train'}
        extra=[r for r in derived['routes'] if 'curriculum_parent_route' in r]
        self.assertEqual(len(extra),24)
        self.assertTrue(all(r['curriculum_parent_route'] in original_train for r in extra))
        for split in ('validation','evaluation'):
            self.assertEqual([s for s in source['scenarios'] if s['split']==split],[s for s in derived['scenarios'] if s['split']==split])
            self.assertEqual([r for r in source['routes'] if r['split']==split],[r for r in derived['routes'] if r['split']==split])

    def test_final_actor_excludes_motion_and_history_while_critic_has_motion(self):
        class MotionToy(Toy):observation_space=gym.spaces.Box(-1,1,(31,),np.float32)
        torch.set_num_threads(2)
        model=PPO(FinalDirectPolicy,MotionToy(),n_steps=8,batch_size=4,n_epochs=1,device='cpu')
        model.learn(16)
        x=torch.randn(2,31,requires_grad=True)
        dist=model.policy.get_distribution(x)
        (dist.steer.mean.sum()+dist.throttle_gate.logits.sum()+dist.brake_gate.logits.sum()).backward()
        self.assertTrue(torch.equal(x.grad[:,[25,26,29,30]],torch.zeros(2,4)))
        self.assertEqual(model.policy.features_extractor.features_dim,29)
    def test_motion_state_schema_ppo_and_reward_penalty(self):
        class MotionToy(Toy):observation_space=gym.spaces.Box(-1,1,(31,),np.float32)
        torch.set_num_threads(2)
        model=PPO(DirectBranchedPolicy,MotionToy(),n_steps=8,batch_size=4,n_epochs=1,device='cpu')
        # Check branch dimensions without requiring a running simulator.
        action=model.predict(np.zeros(31,np.float32),deterministic=True)[0]
        self.assertEqual(action.shape,(3,));self.assertEqual(model.policy.features_extractor.features_dim,29)
        action=np.array([.1,.3,.2],np.float32)
        env=DirectEnv.__new__(DirectEnv)
        with patch('learning.state_env.StateDrivingEnv.step',return_value=(np.zeros(31),1.,False,False,dict(speed_mps=10.,speed_cap_mps=7.))) as step:
            _,reward,_,_,info=env.step(action)
        np.testing.assert_array_equal(step.call_args.args[0],action)
        self.assertAlmostEqual(reward,.46);self.assertAlmostEqual(info['speeding_penalty_extra'],.54)
    def test_signal_sensing_ignores_opposite_direction_light(self):
        line=dict(center=[10,0,0],forward=[-1,0,0],half_width=2,light_id='opposite')
        sensed=upcoming_signal([0,0,0],0,[line],lambda _: 'red')
        self.assertEqual(sensed,[1.,0.,0.,0.,1.])
        line['forward']=[1,0,0]
        self.assertEqual(upcoming_signal([0,0,0],0,[line],lambda _:'red'),[.2,1.,0.,0.,0.])
    def test_environment_forwards_all_three_learned_actuators_unchanged(self):
        controls=[]
        env=DrivingEnv.__new__(DrivingEnv)
        env.done=False;env.manifest={'action_mode':'steer_throttle_brake'}
        env.ego=SimpleNamespace(apply_control=controls.append)
        env.config=SimpleNamespace(action_ticks=2,physics_dt=.05)
        env.tick_number=0;env.light_lookup={};env._lights_at=lambda _:None
        def unavailable():raise RuntimeError('End test after actuator application')
        env.world=SimpleNamespace(tick=unavailable)
        with self.assertRaises(InvalidAttempt):DrivingEnv.step(env,np.array([.35,.42,.13]))
        self.assertAlmostEqual(controls[0].steer,.35,places=6)
        self.assertAlmostEqual(controls[0].throttle,.42,places=6)
        self.assertAlmostEqual(controls[0].brake,.13,places=6)

    def test_steering_has_no_signal_shortcut_and_mirror_is_involutive(self):
        model=PPO(DirectBranchedPolicy,Toy(),n_steps=8,batch_size=4,device='cpu')
        x=torch.randn(2,29,requires_grad=True)
        model.policy.get_distribution(x).steer.mean.sum().backward()
        self.assertTrue(torch.equal(x.grad[:,17:27],torch.zeros(2,10)))
        y=torch.randn(2,3);mx,my=mirror_samples(x.detach(),y);xx,yy=mirror_samples(mx,my)
        self.assertTrue(torch.equal(xx,x.detach()));self.assertTrue(torch.equal(yy,y))
        self.assertTrue(torch.equal(my[:,1:],y[:,1:]))
    def test_distribution_zero_pedals_and_finite_gradients(self):
        raw=torch.zeros(2,7,requires_grad=True)
        dist=ActuatorDistribution().proba_distribution(raw,torch.tensor([-2.5]))
        np.testing.assert_array_equal(dist.mode().detach()[:,1:].numpy(),np.zeros((2,2)))
        actions=dist.sample();loss=-dist.log_prob(actions).mean()
        loss.backward();self.assertTrue(torch.isfinite(raw.grad).all())
        self.assertEqual(dist.entropy().shape,(2,))

    def test_ppo_learns_saves_and_cannot_copy_previous_controls(self):
        torch.set_num_threads(2)
        model=PPO(DirectPolicy,Toy(),n_steps=8,batch_size=4,n_epochs=1,device='cpu')
        model.learn(16)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'model.zip';model.save(path);loaded=PPO.load(path,device='cpu')
            x=np.zeros(29,np.float32);changed=x.copy();changed[25:27]=[1,-1]
            np.testing.assert_array_equal(loaded.predict(x,deterministic=True)[0],loaded.predict(changed,deterministic=True)[0])
            obs=torch.zeros(2,29,requires_grad=True)
            loaded.policy.get_distribution(obs).steer.mean.sum().backward()
            self.assertTrue(torch.equal(obs.grad[:,25:27],torch.zeros(2,2)))
