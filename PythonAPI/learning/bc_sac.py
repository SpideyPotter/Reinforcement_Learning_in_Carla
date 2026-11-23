"""Human BC -> SAC, two direct actuators, with audited all-attempt replay.

Routes 08/09 appear in the requested all-64 replay and are therefore SEEN by SAC.
No geometric steering, speed controller, signal guard or parking controller.
"""
import copy
import hashlib
import json
from pathlib import Path
import gymnasium as gym
import numpy as np
import torch
from torch import nn
from stable_baselines3 import SAC
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.utils import polyak_update
from .core import dump,digest,read_manifest
from .state_env import StateDrivingEnv
from .signal_features import upcoming_signal
from .signal_timing import signal_phase


class MaskedNormalization(BaseFeaturesExtractor):
    """29-field contract, with both prior-control slots physically masked to zero."""
    def __init__(self,observation_space):
        if observation_space.shape!=(29,):raise ValueError('Expected 29 state features')
        super().__init__(observation_space,29)
        mask=torch.ones(29);mask[25:27]=0
        self.register_buffer('mask',mask);self.register_buffer('mean',torch.zeros(29));self.register_buffer('scale',torch.ones(29))
    def forward(self,x):return (((x*self.mask-self.mean)/self.scale).clamp(-10,10))*self.mask
    def fit(self,x):
        with torch.no_grad():
            self.mean.copy_((x*self.mask).mean(0));self.scale.copy_((x*self.mask).std(0).clamp(min=.05))


class SpaceOnly(gym.Env):
    observation_space=gym.spaces.Box(-1,1,(29,),np.float32)
    action_space=gym.spaces.Box(-1,1,(2,),np.float32)
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed);return np.zeros(29,np.float32),{}
    def step(self,action):raise RuntimeError('Offline construction only')


class SACDrivingEnv(StateDrivingEnv):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if self.benchmark['action_mode']!='steer_longitudinal':
            self.close();raise ValueError('SAC requires the two-actuator manifest')
    def _observation(self,image):
        obs=super()._observation(image)
        velocity=self.ego.get_velocity();forward=self.ego.get_transform().get_forward_vector()
        signed=velocity.x*forward.x+velocity.y*forward.y+velocity.z*forward.z
        obs=np.r_[obs,signed/15,0.].astype(np.float32)
        obs[20:25]=upcoming_signal(self._front(),self.ego.get_transform().rotation.yaw,self.manifest['stop_lines'],
                                   lambda key:str(self.light_lookup[key].get_state()).lower())
        return np.clip(obs,-1,1)
    def step(self,action):
        obs,reward,done,truncated,info=super().step(action)
        extra=1.8*max(0.,info['speed_mps']-info['speed_cap_mps'])*.1
        reward-=extra;info.update(reward=reward,speeding_penalty_extra=extra)
        return obs,reward,done,truncated,info


def make_manifest(source,out):
    m=copy.deepcopy(read_manifest(source));parent=m.pop('sha256')
    m.update(action_mode='steer_longitudinal',parent_recording_manifest_sha256=parent,
             observation_revision='forward_facing_signals_v1',reward_revision='speeding_coefficient_2_v1',
             policy_contract='29 -> 256 -> 256 -> 2; tanh steer/signed pedal; forward gear; no driving controller',
             replay_split_notice='All 64 attempts requested: includes routes08/09, so their SAC checks are seen-route evaluations.')
    m['sha256']=digest(m);dump(out,m);return m


def make_sac(env=None,seed=0,buffer_size=500000):
    model=SAC('MlpPolicy',env or SpaceOnly(),policy_kwargs=dict(net_arch=[256,256],activation_fn=nn.ELU,
                  features_extractor_class=MaskedNormalization),
              learning_rate=1e-4,buffer_size=buffer_size,learning_starts=0,batch_size=256,
              train_freq=4,gradient_steps=1,tau=.005,gamma=.995,
              ent_coef='auto_0.01',target_entropy=-3.,device='cpu',seed=seed,verbose=0)
    with torch.no_grad():
        model.actor.log_std.weight.zero_();model.actor.log_std.bias.copy_(torch.tensor([np.log(.03),np.log(.08)]))
    return model


def valid_forward(row):
    return row['action'][2]>=0 and row['observation'][28]<.5 and row['next_observation'][28]<.5


def terminal_flags(row,last,outcome):
    terminated=bool(row['terminated']);truncated=bool(row['truncated'])
    interrupted=bool(last and not terminated and not truncated)
    return terminated or truncated or interrupted, (truncated or interrupted) and not terminated


def prepare_data(directory,manifest_path):
    m=read_manifest(manifest_path);routes={r['id']:r for r in m['routes']};known={s['id']:s for s in m['scenarios']}
    layout=json.loads((Path(manifest_path).parent/'signal-layout-town02.json').read_text())
    if layout['map_sha256']!=m['map_sha256']:raise ValueError('Signal layout map mismatch')
    o=[];no=[];a=[];rewards=[];dones=[];timeouts=[];train=[];val=[];weights=[];audit=[]
    for path in sorted(Path(directory).glob('*-transitions.json')):
        data=json.loads(path.read_text());scenario=data['scenario']
        if data['manifest_sha256']!=m['sha256'] or data['features']!=m['features'] or scenario!=known.get(scenario['id']):
            raise ValueError(f'Incompatible episode: {path}')
        if scenario['route_id'] in ('route-10','route-11'):raise ValueError('Final evaluation data must not enter replay')
        rows=data['transitions'];telemetry=json.loads(path.with_name(path.name.replace('-transitions.json','-telemetry.json')).read_text())
        if len(rows)!=len(telemetry):raise ValueError('Telemetry length mismatch')
        route=routes[scenario['route_id']]
        states=[]
        for i in range(len(rows)+1):
            x=np.array(rows[0]['observation'] if i==0 else rows[i-1]['next_observation'],np.float32)
            pose=telemetry[i-1] if i else dict(position=[route['start'][k] for k in ('x','y','z')],yaw=route['start']['yaw'])
            yaw=np.deg2rad(pose['yaw']);front=np.array(pose['position'][:2])+layout['extent_x']*np.array([np.cos(yaw),np.sin(yaw)])
            def state(key):
                arm,count=layout['arms'][key]
                return signal_phase(max(0,i*.1-.05),scenario['light_offset_s'],arm,count,scenario['kind']=='red_light')[0]
            x[20:25]=upcoming_signal(front,pose['yaw'],route['stop_lines'],state)
            states.append(x)
        # Keep windows around starts, braking and light changes while thinning idle.
        important=np.array([r['action'][1]<-.05 or (r['observation'][0]*15<.3 and r['action'][1]>.1) or
                             (i>0 and np.any(states[i][21:25]!=states[i-1][21:25])) for i,r in enumerate(rows)])
        preserve=np.convolve(important.astype(int),np.ones(min(21,len(rows)),int),mode='same')>0
        contributed=reverse_excluded=bc_kept=0
        accepted=bool(data.get('accepted') and data['outcome']=='success' and not data.get('flagged'))
        for i,row in enumerate(rows):
            if row['next_frame']-row['frame']!=2 or telemetry[i]['frame']!=row['next_frame']:raise ValueError('Frame mismatch')
            if i and (rows[i-1]['next_frame']!=row['frame'] or rows[i-1]['next_observation']!=row['observation']):raise ValueError('Source discontinuity')
            if not valid_forward(row):reverse_excluded+=1;continue
            x,nx=states[i],states[i+1];action=np.array(row['action'][:2],np.float32)
            if x.shape!=(29,) or not np.isfinite(x).all() or not np.isfinite(nx).all() or not np.isfinite(action).all():raise ValueError('Invalid source values')
            done,timeout=terminal_flags(row,i==len(rows)-1,data['outcome'])
            penalty=1.8*max(0.,telemetry[i]['speed_mps']-telemetry[i]['speed_cap_mps'])*.1
            index=len(o);o.append(x);no.append(nx);a.append(action);rewards.append(float(row['reward'])-penalty);dones.append(done);timeouts.append(timeout);contributed+=1
            if not accepted:continue
            idle=x[0]*15<.1 and abs(action[1])<.03
            if idle and not preserve[i] and i%5!=0:continue
            weight=1.
            if abs(action[0])>.1:weight=max(weight,3.)
            if action[1]<-.05:weight=max(weight,3.)
            if x[0]*15<.3 and action[1]>.1:weight=max(weight,5.)
            if x[20]*50<15 and any(x[21:24]):weight=max(weight,2.)
            if x[19]>.5:weight=max(weight,3.)
            weights.append((index,weight));(train if scenario['split']=='train' else val).append(index);bc_kept+=1
        audit.append(dict(file=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),scenario=scenario,
                          outcome=data['outcome'],accepted=accepted,source_rows=len(rows),replay_rows=contributed,
                          reverse_or_gear_switch_excluded=reverse_excluded,bc_samples=bc_kept))
    if len(audit)!=64:raise ValueError(f'Expected all64 attempts; found {len(audit)}')
    if not all(e['replay_rows'] for e in audit):raise ValueError('An episode contributed no usable replay rows')
    w=np.ones(len(o),np.float32)
    for index,weight in weights:w[index]=weight
    arrays=dict(observations=np.stack(o),next_observations=np.stack(no),actions=np.stack(a),
                rewards=np.array(rewards,np.float32),dones=np.array(dones,bool),timeouts=np.array(timeouts,bool),
                bc_train=np.array(train),bc_val=np.array(val),bc_weights=w)
    return arrays,audit


def prefill(model,arrays):
    for i in range(len(arrays['actions'])):
        model.replay_buffer.add(arrays['observations'][i:i+1],arrays['next_observations'][i:i+1],arrays['actions'][i:i+1],
                               arrays['rewards'][i:i+1],arrays['dones'][i:i+1],
                               [{'TimeLimit.truncated':bool(arrays['timeouts'][i])}])
    return model.replay_buffer.size()


def warm_critic(model,steps=2000):
    """Calibrate Q on prefilling data before allowing a fresh critic to move BC."""
    actor_before={k:v.clone() for k,v in model.actor.state_dict().items()}
    for _ in range(steps):
        replay=model.replay_buffer.sample(model.batch_size)
        with torch.no_grad():
            action,logprob=model.actor.action_log_prob(replay.next_observations)
            q=torch.cat(model.critic_target(replay.next_observations,action),dim=1).min(1,keepdim=True).values
            alpha=model.log_ent_coef.detach().exp()
            target=replay.rewards+(1-replay.dones)*model.gamma*(q-alpha*logprob.reshape(-1,1))
        loss=.5*sum(nn.functional.mse_loss(q,target) for q in model.critic(replay.observations,replay.actions))
        model.critic.optimizer.zero_grad();loss.backward();model.critic.optimizer.step()
        polyak_update(model.critic.parameters(),model.critic_target.parameters(),model.tau)
    for k,v in model.actor.state_dict().items():
        if not torch.equal(actor_before[k],v):raise AssertionError('Critic warmup changed BC actor')
    return float(loss.detach())
