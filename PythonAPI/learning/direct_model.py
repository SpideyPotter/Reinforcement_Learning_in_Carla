"""Direct learned vehicle actuators. No geometric controller or action guard."""
import copy
import json
from pathlib import Path
import gymnasium as gym
import numpy as np
import torch
from torch import nn
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.distributions import Distribution
from .core import digest, dump, read_manifest
from .state_env import StateDrivingEnv
from .state_workflow import HistoryFreeExtractor
from .signal_features import upcoming_signal
from .signal_timing import signal_phase
from .anchored_ppo import AnchoredPPO


class ActuatorMeans(nn.Module):
    def forward(self, x):
        return torch.cat((torch.tanh(x[..., :1]), torch.sigmoid(x[..., 1:])), dim=-1)


class ActuatorDistribution(Distribution):
    """Continuous actuators with learned release/press gates for exact zero pedals."""
    def proba_distribution_net(self,latent_dim,log_std_init=-2.5):
        return nn.Linear(latent_dim,7),nn.Parameter(torch.ones(1)*log_std_init)

    def proba_distribution(self,raw,log_std):
        self.steer=torch.distributions.Normal(torch.tanh(raw[:,:1]),log_std.exp())
        self.throttle_gate=torch.distributions.Bernoulli(logits=raw[:,1])
        self.throttle=torch.distributions.Beta(torch.nn.functional.softplus(raw[:,2])+1,
                                              torch.nn.functional.softplus(raw[:,3])+1)
        self.brake_gate=torch.distributions.Bernoulli(logits=raw[:,4])
        self.brake=torch.distributions.Beta(torch.nn.functional.softplus(raw[:,5])+1,
                                           torch.nn.functional.softplus(raw[:,6])+1)
        self.distribution=self
        return self

    @property
    def mean(self):
        return self.mode()

    def mode(self):
        return torch.cat((self.steer.mean,(self.throttle.mean*self.throttle_gate.probs*(self.throttle_gate.probs>.5))[:,None],
                          (self.brake.mean*self.brake_gate.probs*(self.brake_gate.probs>.5))[:,None]),dim=-1)

    def sample(self):
        return torch.cat((self.steer.rsample(),(self.throttle.sample()*self.throttle_gate.sample())[:,None],
                          (self.brake.sample()*self.brake_gate.sample())[:,None]),dim=-1)

    def log_prob(self,actions):
        throttle_on=(actions[:,1]>0).float();brake_on=(actions[:,2]>0).float()
        return (self.steer.log_prob(actions[:,:1]).sum(-1)+
                self.throttle_gate.log_prob(throttle_on)+throttle_on*self.throttle.log_prob(actions[:,1].clamp(1e-6,1-1e-6))+
                self.brake_gate.log_prob(brake_on)+brake_on*self.brake.log_prob(actions[:,2].clamp(1e-6,1-1e-6)))

    def entropy(self):
        return (self.steer.entropy().sum(-1)+self.throttle_gate.entropy()+self.throttle_gate.probs*self.throttle.entropy()+
                self.brake_gate.entropy()+self.brake_gate.probs*self.brake.entropy())
    def actions_from_params(self,raw,log_std,deterministic=False):
        return self.proba_distribution(raw,log_std).get_actions(deterministic)
    def log_prob_from_params(self,raw,log_std):
        actions=self.actions_from_params(raw,log_std)
        return actions,self.log_prob(actions)


class NormalizedFeatures(HistoryFreeExtractor):
    def __init__(self,observation_space):
        super().__init__(observation_space)
        self.register_buffer('mean',torch.zeros(self.features_dim))
        self.register_buffer('scale',torch.ones(self.features_dim))

    def forward(self,x):
        return ((super().forward(x)-self.mean)/self.scale).clamp(-10,10)

    def fit(self,x):
        features=HistoryFreeExtractor.forward(self,x)
        self.mean.copy_(features.mean(0));self.scale.copy_(features.std(0).clamp(min=.05))


class DirectPolicy(ActorCriticPolicy):
    def __init__(self, *args, **kwargs):
        kwargs.update(net_arch=dict(pi=[256,256],vf=[256,256]), activation_fn=nn.ELU,
                      features_extractor_class=NormalizedFeatures, ortho_init=False,
                      log_std_init=float(np.log(.08)))
        super().__init__(*args, **kwargs)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.action_dist=ActuatorDistribution()
        self.action_net,self.log_std=self.action_dist.proba_distribution_net(self.mlp_extractor.latent_dim_pi)
        self.optimizer=self.optimizer_class(self.parameters(),lr=lr_schedule(1),**self.optimizer_kwargs)

    def _get_action_dist_from_latent(self,latent_pi):
        return self.action_dist.proba_distribution(self.action_net(latent_pi),self.log_std)


class DirectEnv(StateDrivingEnv):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if self.benchmark['action_mode']!='steer_throttle_brake':
            self.close();raise ValueError('Direct actuator manifest required')
        self.action_space=gym.spaces.Box(np.array([-1,0,0],np.float32),np.ones(3,np.float32))

    def _observation(self,image):
        obs=super()._observation(image)
        pose=self.ego.get_transform()
        obs[20:25]=upcoming_signal(self._front(),pose.rotation.yaw,self.manifest['stop_lines'],
                                  lambda key:str(self.light_lookup[key].get_state()).lower())
        if self.benchmark.get('motion_features'):
            acceleration=(self.ego.get_velocity().length()-self.previous_speed)/.1
            obs=np.r_[obs,np.clip(self.ego.get_angular_velocity().z/90,-1,1),np.clip(acceleration/10,-1,1)].astype(np.float32)
        return obs

    def step(self,action):
        obs,reward,done,truncated,info=super().step(action)
        # Progress pays roughly v*dt; a .2 speeding coefficient rewards extra speed.
        # Penalize speeding above that marginal progress gain, without overriding controls.
        extra=1.8*max(0.,info['speed_mps']-info['speed_cap_mps'])*.1
        reward-=extra;info.update(reward=reward,speeding_penalty_extra=extra)
        return obs,reward,done,truncated,info


class ActorBranches(nn.Module):
    def __init__(self,input_dim=27):
        super().__init__()
        indices=[0,*range(4,17),25]+([27,28] if input_dim==29 else [])
        self.register_buffer('steer_indices',torch.tensor(indices))
        self.steering=nn.Sequential(nn.Linear(len(indices),128),nn.ELU(),nn.Linear(128,128),nn.ELU())
        self.pedals=nn.Sequential(nn.Linear(input_dim,128),nn.ELU(),nn.Linear(128,128),nn.ELU())
    def forward(self,x):
        return torch.cat((self.steering(x[:,self.steer_indices]),self.pedals(x)),dim=-1)


class BranchExtractor(nn.Module):
    latent_dim_pi=256
    latent_dim_vf=256
    def __init__(self,input_dim=27):
        super().__init__();self.policy_net=ActorBranches(input_dim)
        self.value_net=nn.Sequential(nn.Linear(input_dim,256),nn.ELU(),nn.Linear(256,256),nn.ELU())
    def forward_actor(self,x):return self.policy_net(x)
    def forward_critic(self,x):return self.value_net(x)
    def forward(self,x):return self.forward_actor(x),self.forward_critic(x)


class BranchHeads(nn.Module):
    def __init__(self):
        super().__init__();self.steering=nn.Linear(128,1);self.pedals=nn.Linear(128,6)
    def forward(self,x):return torch.cat((self.steering(x[:,:128]),self.pedals(x[:,128:])),dim=-1)


class DirectBranchedPolicy(DirectPolicy):
    def _build_mlp_extractor(self):self.mlp_extractor=BranchExtractor(self.features_dim).to(self.device)
    def _build(self,lr_schedule):
        super()._build(lr_schedule);self.action_net=BranchHeads()
        self.optimizer=self.optimizer_class(self.parameters(),lr=lr_schedule(1),**self.optimizer_kwargs)


class ActorWithoutMotionCopy(ActorBranches):
    def __init__(self):super().__init__(27)
    def forward(self,x):return super().forward(x[:,:27])


class FinalDirectPolicy(DirectBranchedPolicy):
    """Keep motion feedback for the critic, without an actor action-copy proxy."""
    def _build_mlp_extractor(self):
        self.mlp_extractor=BranchExtractor(self.features_dim).to(self.device)
        self.mlp_extractor.policy_net=ActorWithoutMotionCopy().to(self.device)


def make_direct_model(env,seed=0):
    return AnchoredPPO(FinalDirectPolicy,env,n_steps=1000,batch_size=100,n_epochs=5,
               learning_rate=3e-5,clip_range=.1,target_kl=.01,ent_coef=0.,gamma=.995,
               device='cpu',seed=seed,verbose=0)


def derived_manifest(source,output):
    manifest=copy.deepcopy(read_manifest(source))
    parent=manifest.pop('sha256')
    manifest['action_mode']='steer_throttle_brake'
    manifest['parent_recording_manifest_sha256']=parent
    manifest['policy_contract']='NN directly outputs steer[-1,1], throttle[0,1], brake[0,1]; forward gear; no action overrides.'
    manifest['observation_revision']='forward_facing_signals_v1'
    manifest['features']+=['yaw_rate/90','acceleration/10']
    manifest['motion_features']=True
    manifest['reward_revision']='speeding_coefficient_2_v1'
    # Train-only resets expose later turns and parking even if early mistakes end a drive.
    # Validation/evaluation routes and scenarios are retained exactly as recorded.
    extra_routes=[];extra_scenarios=[]
    for route in manifest['routes']:
        if route['split']!='train':continue
        xy=np.array([r['position'][:2] for r in route['route']])
        cumulative=np.r_[0,np.linalg.norm(np.diff(xy,axis=0),axis=1).cumsum()]
        for j,distance in enumerate((cumulative[-1]/3,2*cumulative[-1]/3,max(0,cumulative[-1]-35))):
            index=min(len(xy)-3,int(np.searchsorted(cumulative,distance)))
            segment=copy.deepcopy(route);segment['id']=route['id']+f'-segment-{j}'
            segment['curriculum_parent_route']=route['id'];segment['route']=segment['route'][index:]
            segment['length_m']=float(cumulative[-1]-cumulative[index])
            row=segment['route'][0]
            segment['start']=dict(x=row['position'][0],y=row['position'][1],z=row['position'][2]+.5,
                                  yaw=row['yaw'],pitch=0.,roll=0.)
            extra_routes.append(segment)
            extra_scenarios.append(dict(id=segment['id'],route_id=segment['id'],split='train',kind='ordinary',
                                        seed=21000+len(extra_scenarios),light_offset_s=j*25,lead_kmh=20))
    manifest['routes']+=extra_routes;manifest['scenarios']+=extra_scenarios
    manifest['training_curriculum']='50% full training routes, 50% suffix routes from training roads only; all validation/evaluation routes excluded.'
    # The direct experiment retains the same route geometry, lights, termination and reward.
    manifest['sha256']=digest(manifest)
    dump(output,manifest)
    return manifest


def actuator_samples(root,source_manifest):
    manifest=read_manifest(source_manifest)
    known={s['id']:s for s in manifest['scenarios']}
    routes={r['id']:r for r in manifest['routes']}
    layout=json.loads((Path(source_manifest).parent/'signal-layout-town02.json').read_text())
    if layout['map_sha256']!=manifest['map_sha256']:raise ValueError('Signal layout map mismatch')
    pools={'train':[],'validation':[]};audit=[]
    for path in sorted(Path(root).glob('*-transitions.json')):
        d=json.loads(path.read_text())
        if not d.get('accepted') or d.get('outcome')!='success' or d.get('flagged'):continue
        scenario=d['scenario'];split=scenario['split']
        if scenario!=known.get(scenario['id']) or d['manifest_sha256']!=manifest['sha256'] or d['features']!=manifest['features']:
            raise ValueError(f'Incompatible human recording: {path}')
        if d.get('source')!='human_sim':raise ValueError('Only human simulator data allowed')
        if split not in pools:continue
        rows=d['transitions'];excluded_reverse=excluded_idle=signal_changes=0
        telemetry=json.loads(Path(str(path).replace('-transitions.json','-telemetry.json')).read_text())
        route=routes[scenario['route_id']]
        if len(telemetry)!=len(rows):raise ValueError('Replay telemetry length mismatch')
        for i,row in enumerate(rows):
            obs=np.array(row['observation'],np.float32);action=np.array(row['action'],np.float32)
            pose=telemetry[i-1] if i else dict(position=[route['start'][k] for k in ('x','y','z')],yaw=route['start']['yaw'])
            angle=np.deg2rad(pose['yaw']);front=np.array(pose['position'][:2])+layout['extent_x']*np.array([np.cos(angle),np.sin(angle)])
            def state_for(key):
                arm,count=layout['arms'][key]
                return signal_phase(max(0,i*.1-.05),scenario['light_offset_s'],arm,count,scenario['kind']=='red_light')[0]
            signals=upcoming_signal(front,pose['yaw'],route['stop_lines'],state_for)
            signal_changes+=bool(np.any(obs[21:25]!=signals[1:]))
            obs[20:25]=signals
            if i>=2:
                previous=telemetry[i-2]
                yaw_rate=((pose['yaw']-previous['yaw']+180)%360-180)/.1
                acceleration=(pose['speed_mps']-previous['speed_mps'])/.1
            else:yaw_rate=acceleration=0.
            obs=np.r_[obs,np.clip(yaw_rate/90,-1,1),np.clip(acceleration/10,-1,1)].astype(np.float32)
            if not np.isfinite(obs).all() or not np.isfinite(action).all():raise ValueError('Nonfinite recording')
            if row['next_frame']-row['frame']!=2:raise ValueError('Invalid recording timing')
            if i and rows[i-1]['next_frame']!=row['frame']:raise ValueError('Discontinuous recording')
            if action[2]<0 or obs[28]>.5:
                excluded_reverse+=1;continue
            # Omit discretionary stationary hesitation, not genuine signal/parking stops.
            future=rows[i:min(len(rows),i+20)]
            restarting=any(r['action'][1]>.15 for r in future)
            waiting=obs[21]>.5 or obs[22]>.5 or obs[19]>.5 or obs[2]*100<4
            if obs[0]*15<.15 and action[1]<=.03 and not waiting:
                excluded_idle+=1;continue
            weight=1.
            if abs(action[0])>.1:weight=3.
            if obs[0]*15<.3 and action[1]>.15:weight=5.
            target=[float(action[0]),max(0.,float(action[1])),max(0.,float(-action[1]))]
            pools[split].append((obs,target,weight))
        audit.append(dict(file=str(path.resolve()),scenario=scenario,rows=len(rows),reverse_excluded=excluded_reverse,idle_excluded=excluded_idle,signal_state_changes=signal_changes))
    arrays={}
    for split,rows in pools.items():
        if not rows:raise ValueError(f'Empty {split} data')
        arrays[split]=(np.stack([r[0] for r in rows]),np.array([r[1] for r in rows],np.float32),np.array([r[2] for r in rows],np.float32))
    return arrays,audit


def mirror_samples(x,y):
    """Reflect ego-relative geometry and human steering; retain human pedal labels."""
    x=x.clone();y=y.clone()
    x[:,[4,5,8,10,12,14,16,25]]*=-1
    if x.shape[1]==31:x[:,29]*=-1
    y[:,0]*=-1
    return x,y
