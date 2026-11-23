"""Resumable BC -> SAC200k, successful-only imitation, all64-attempt replay."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import time
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from .bc_sac import SACDrivingEnv,SpaceOnly,make_sac,make_manifest,prepare_data,prefill,warm_critic
from .core import dump,read_manifest
from .metrics import aggregate,rank
from .state_workflow import run_scenarios

SOURCE=Path('learning/artifacts/activities/benchmark-parking.json')
DATA=Path('learning/artifacts/activities/human-sim-parking')


def save_model(model,path):
    temporary=path.with_name(path.stem+'.partial.zip');model.save(temporary);temporary.replace(path)


def save_pair(model,root,tag):
    model_path=root/f'sac-{tag}.zip';buffer_path=root/f'replay-{tag}.pkl'
    save_model(model,model_path)
    temporary=buffer_path.with_name(buffer_path.stem+'.partial.pkl')
    model.save_replay_buffer(temporary);temporary.replace(buffer_path)
    record=dict(steps=model.num_timesteps,model=model_path.name,replay=buffer_path.name,replay_size=model.replay_buffer.size())
    dump(root/'checkpoint.json',record)
    return record


class Progress(BaseCallback):
    def __init__(self,root,started):super().__init__();self.root=root;self.started=started
    def _on_step(self):return True
    def _on_rollout_end(self):
        if self.num_timesteps%10000==0:
            record=save_pair(self.model,self.root,'latest')
            dump(self.root/'status.json',dict(phase='sac_training',pid=os.getpid(),target_steps=200000,
                 **record,wall_seconds=time.perf_counter()-self.started))
            print(f'SAC {self.num_timesteps}/200000; replay={record["replay_size"]}',flush=True)


def metrics(model,x,y):
    with torch.no_grad():
        predicted=model.actor(x,deterministic=True);error=predicted-y
        return dict(steering_mse=float((error[:,0]**2).mean()),longitudinal_mse=float((error[:,1]**2).mean()),
                    steering_mae=float(error[:,0].abs().mean()),longitudinal_mae=float(error[:,1].abs().mean()))


def evaluate_or_read(env,scenarios,directory,model,label):
    if (directory/'run.json').exists() and json.loads((directory/'run.json').read_text()).get('complete'):
        return json.loads((directory/'episodes.json').read_text())
    return run_scenarios(env,scenarios,directory,model,model_id=label)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--epochs',type=int,default=60)
    args=parser.parse_args();root=args.out
    torch.set_num_threads(2);torch.manual_seed(0);np.random.seed(0)
    started=time.perf_counter();env=None;rl=None
    if args.resume:
        if not (root/'checkpoint.json').exists():raise ValueError('No paired SAC checkpoint to resume')
    else:root.mkdir(parents=True,exist_ok=False)
    def phase(name,**fields):
        dump(root/'status.json',dict(phase=name,pid=os.getpid(),wall_seconds=time.perf_counter()-started,**fields))
        print('BC-SAC PHASE:',name,fields,flush=True)
    try:
        if not args.resume:
            phase('data_preparation')
            (root/'code').mkdir()
            for name in ('bc_sac.py','bc_sac_workflow.py','environment.py','state_env.py','signal_features.py','signal_timing.py','core.py'):
                shutil.copyfile(Path(__file__).parent/name,root/'code'/name)
            manifest=make_manifest(SOURCE,root/'manifest.json')
            arrays,audit=prepare_data(DATA,SOURCE)
            np.savez_compressed(root/'prepared_data.npz',**arrays)
            dump(root/'data-audit.json',dict(episodes=audit,source_episode_count=len(audit),
                 source_rows=sum(e['source_rows'] for e in audit),replay_rows=len(arrays['actions']),
                 reverse_or_switch_rows_excluded=sum(e['reverse_or_gear_switch_excluded'] for e in audit),
                 bc_train_samples=len(arrays['bc_train']),bc_validation_samples=len(arrays['bc_val']),
                 bc_rule='Only accepted successful human demonstrations; routes00-07 train,08-09 BC validation',
                 replay_rule='All64 episodes including failures and routes08/09; usable forward transitions only',
                 evaluation_notice='Routes08/09 are SEEN by SAC replay. Routes10/11 never enter updates.'))
            model=make_sac()
            x=torch.tensor(arrays['observations'][arrays['bc_train']]);y=torch.tensor(arrays['actions'][arrays['bc_train']])
            weights=torch.tensor(arrays['bc_weights'][arrays['bc_train']])
            vx=torch.tensor(arrays['observations'][arrays['bc_val']]);vy=torch.tensor(arrays['actions'][arrays['bc_val']])
            model.actor.features_extractor.fit(x)
            for critic in (model.critic,model.critic_target):critic.features_extractor.load_state_dict(model.actor.features_extractor.state_dict())
            optimizer=torch.optim.Adam(list(model.actor.latent_pi.parameters())+list(model.actor.mu.parameters()),lr=3e-4)
            history=[]
            for epoch in range(1,args.epochs+1):
                model.policy.set_training_mode(True)
                for batch in torch.randperm(len(x)).split(256):
                    predicted=model.actor(x[batch],deterministic=True)
                    loss=(((predicted-y[batch])**2)*torch.tensor([4.,1.])*weights[batch,None]).mean()
                    optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.actor.parameters(),1.);optimizer.step()
                model.policy.set_training_mode(False)
                val=metrics(model,vx,vy);history.append(dict(epoch=epoch,**val));dump(root/'bc-history.json',history)
                phase('behavior_cloning',epoch=epoch,epochs=args.epochs,validation=val)
                if epoch%20==0 or epoch==args.epochs:save_model(model,root/f'bc-epoch-{epoch}.zip')
            phase('bc_closed_loop_selection')
            env=SACDrivingEnv(root/'manifest.json')
            checks=[s for s in manifest['scenarios'] if s['split']=='validation']
            best=None;selection=None
            for path in sorted(root.glob('bc-epoch-*.zip'),key=lambda p:int(p.stem.split('-')[-1])):
                candidate=SAC.load(path,device='cpu')
                episodes=evaluate_or_read(env,checks,root/(path.stem+'-validation'),candidate,path.stem)
                score=rank(episodes)
                if best is None or score>best:
                    best=score;selection=dict(epoch=int(path.stem.split('-')[-1]),rank=list(score),validation=aggregate(episodes))
                    save_model(candidate,root/'bc-best.zip');dump(root/'bc-selection.json',selection)
            bc=SAC.load(root/'bc-best.zip',device='cpu')
            rl=make_sac(env,seed=1)
            rl.actor.load_state_dict(bc.actor.state_dict())
            for critic in (rl.critic,rl.critic_target):critic.features_extractor.load_state_dict(bc.actor.features_extractor.state_dict())
            probe=arrays['observations'][arrays['bc_train'][:128]]
            np.testing.assert_allclose(bc.predict(probe,deterministic=True)[0],rl.predict(probe,deterministic=True)[0],atol=1e-6)
            phase('replay_prefill',episodes=64)
            count=prefill(rl,arrays)
            if count!=len(arrays['actions']):raise AssertionError('Replay prefill size mismatch')
            phase('critic_warmup',updates=2000,replay_rows=count)
            warm_loss=warm_critic(rl,2000)
            np.testing.assert_allclose(bc.predict(probe,deterministic=True)[0],rl.predict(probe,deterministic=True)[0],atol=1e-6)
            dump(root/'initialization.json',dict(actor_matches_bc=True,critic_warmup_preserved_actor=True,
                 critic_warmup_updates=2000,final_warmup_loss=warm_loss,prefilled_rows=count,online_steps=0))
            save_pair(rl,root,'initial')
            report=dict(algorithm='BC -> SAC',control_source='learned actuators',network=[29,256,256,2],actions=['steering','signed longitudinal'],
                        bc=selection,replay_episodes=64,replay_transitions=count,online_target_steps=200000,
                        route08_09_checks_are_seen_by_sac=True,checkpoints={},
                        limitations=['SAC replay includes routes08/09 by explicit all64 request; checks are not unseen-route tests.',
                                     'Same-town/shared roads and parking lot; no unseen-town claim.',
                                     'Forward-only learner; reverse/gearchange rows excluded; all64 episodes still contribute.'])
            dump(root/'report.json',report)
        else:
            manifest=read_manifest(root/'manifest.json');arrays=dict(np.load(root/'prepared_data.npz'))
            env=SACDrivingEnv(root/'manifest.json')
            checkpoint=json.loads((root/'checkpoint.json').read_text())
            rl=SAC.load(root/checkpoint['model'],env=env,device='cpu');rl.load_replay_buffer(root/checkpoint['replay'])
            if rl.num_timesteps!=checkpoint['steps'] or rl.replay_buffer.size()!=checkpoint['replay_size']:
                raise ValueError('Checkpoint pair inconsistent; use a fixed completed milestone')
            bc=SAC.load(root/'bc-best.zip',device='cpu');report=json.loads((root/'report.json').read_text())
            checks=[s for s in manifest['scenarios'] if s['split']=='validation']
        for target in (50000,100000,200000):
            if rl.num_timesteps<target:
                phase('sac_training',steps=rl.num_timesteps,target_steps=target,final_target=200000)
                rl.set_env(env,force_reset=True)
                rl.learn(target-rl.num_timesteps,reset_num_timesteps=False,callback=Progress(root,started),log_interval=100)
                if rl.num_timesteps!=target:raise AssertionError('SAC step budget mismatch')
                save_pair(rl,root,str(target))
            if rl.num_timesteps==target:
                phase('seen_route_evaluation',steps=target,routes=['08','09'])
                episodes=evaluate_or_read(env,checks,root/f'sac-{target}-validation',rl,f'SAC {target}; seen routes08/09')
                report['checkpoints'][str(target)]=aggregate(episodes);dump(root/'report.json',report)
        phase('final_route_evaluation',steps=rl.num_timesteps)
        heldout=[s for s in manifest['scenarios'] if s['split']=='evaluation']
        report['final_bc']=aggregate(evaluate_or_read(env,heldout,root/'final-bc',bc,'BC; routes10/11 excluded from updates'))
        report['final_sac']=aggregate(evaluate_or_read(env,heldout,root/'final-sac',rl,'SAC200k; routes10/11 excluded from updates'))
        report['online_steps']=rl.num_timesteps;dump(root/'report.json',report)
        phase('complete',steps=rl.num_timesteps,report=str((root/'report.json').resolve()))
    except BaseException as exc:
        if rl is not None:
            try:save_pair(rl,root,'interrupted')
            except Exception:pass
        phase('failed',error=str(exc));raise
    finally:
        if env:env.close()


if __name__=='__main__':main()
