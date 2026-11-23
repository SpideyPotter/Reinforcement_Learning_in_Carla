"""Human BC -> direct-actuator PPO, with isolated 50k/100k/200k evaluation."""
import argparse
from datetime import datetime
from pathlib import Path
import time
import shutil
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from .core import dump
from .direct_model import DirectEnv,actuator_samples,derived_manifest,make_direct_model,mirror_samples
from .state_workflow import run_scenarios
from .metrics import aggregate,rank

SOURCE=Path('learning/artifacts/activities/benchmark-parking.json')
DATA=Path('learning/artifacts/activities/human-sim-parking')


def offline(model,x,y):
    with torch.no_grad():
        p=model.policy.get_distribution(x).distribution.mean
        error=(p-y).abs()
        metrics=dict(mae=error.mean(0).tolist(),mse=float(((p-y)**2).mean()))
        for name,mask in [('restart',(x[:,0]*15<.3)&(y[:,1]>.15)),('brake',y[:,2]>.1),('turn',y[:,0].abs()>.1)]:
            metrics[name]=dict(samples=int(mask.sum()),mae=error[mask].mean(0).tolist() if mask.any() else [])
        return metrics


class Progress(BaseCallback):
    def __init__(self,root,started):
        super().__init__();self.root=root;self.started=started
    def _on_step(self):
        if self.num_timesteps%10000==0:
            self.model.save(self.root/'ppo-latest.zip')
            dump(self.root/'status.json',dict(phase='reinforcement_learning',steps=self.num_timesteps,
                 target_steps=200000,wall_seconds=time.monotonic()-self.started))
            print(f'PPO {self.num_timesteps}/200000',flush=True)
        return True


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--epochs',type=int,default=100)
    parser.add_argument('--bc-only',action='store_true')
    parser.add_argument('--resume-bc',type=Path)
    parser.add_argument('--init-bc',type=Path,help='Continue supervised training from a direct checkpoint')
    args=parser.parse_args()
    torch.set_num_threads(2);torch.manual_seed(0);np.random.seed(0)
    root=Path('learning/artifacts/activities')/('direct-'+datetime.now().strftime('%Y%m%d-%H%M%S'))
    root.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    (root/'code').mkdir()
    for name in ('direct_workflow.py','direct_model.py','anchored_ppo.py','signal_features.py','environment.py','state_env.py','core.py'):
        shutil.copyfile(Path(__file__).parent/name,root/'code'/name)
    print('DIRECT OUTPUT:',root.resolve(),flush=True)
    manifest=derived_manifest(SOURCE,root/'manifest.json')
    arrays,audit=actuator_samples(DATA,SOURCE)
    dump(root/'dataset-audit.json',dict(episodes=audit,counts={s:len(a[0]) for s,a in arrays.items()},
        actions=['learned steering','learned throttle','learned brake'],previous_controls_excluded=True,
        autonomous_gear='forward',controller_overrides=False))
    print('DATA:',len(audit),'accepted drives;', {s:len(a[0]) for s,a in arrays.items()},flush=True)
    x,y,w=[torch.tensor(a) for a in arrays['train']]
    vx,vy,_=[torch.tensor(a) for a in arrays['validation']]
    env=DirectEnv(root/'manifest.json')
    try:
        model=make_direct_model(env)
        mx,my=mirror_samples(x,y)
        if args.init_bc:
            source=PPO.load(args.init_bc,device='cpu')
            model.policy.mlp_extractor.policy_net.load_state_dict(source.policy.mlp_extractor.policy_net.state_dict())
            model.policy.action_net.load_state_dict(source.policy.action_net.state_dict())
            with torch.no_grad():
                for name in ('mean','scale'):
                    before=getattr(source.policy.features_extractor,name)
                    getattr(model.policy.features_extractor,name)[:len(before)].copy_(before)
            dump(root/'bc-initialization.json',dict(checkpoint=str(args.init_bc.resolve()),
                 note='Actor weights and original input normalization retained; new physical motion fields are critic-only.'))
        else:
            with torch.no_grad():model.policy.features_extractor.fit(torch.cat((x,mx)))
        parameters=list(model.policy.mlp_extractor.policy_net.parameters())+list(model.policy.action_net.parameters())
        optimizer=torch.optim.Adam(parameters,lr=3e-4)
        history=[];best=(-1,-1,-1e10);selected_epoch=0
        validation=[s for s in manifest['scenarios'] if s['split']=='validation']
        training_check=[s for s in manifest['scenarios'] if s['id'] in ('route-00-0','route-01-0')]
        if args.resume_bc:
            restored=PPO.load(args.resume_bc,env=env,device='cpu')
            model.policy.load_state_dict(restored.policy.state_dict())
            model.save(root/'bc-best.zip');selected_epoch='restored'
            baseline=run_scenarios(env,validation,root/'bc-validation-restored',model,model_id='direct BC restored')
            dump(root/'bc-source.json',dict(checkpoint=str(args.resume_bc.resolve()),validation=aggregate(baseline)))
        for epoch in range(1,1 if args.resume_bc else args.epochs+1):
            model.policy.set_training_mode(True)
            indices=torch.randperm(len(x))
            for batch in indices.split(256):
                bx=torch.cat((x[batch],mx[batch]));by=torch.cat((y[batch],my[batch]));bw=w[batch].repeat(2)
                distribution=model.policy.get_distribution(bx)
                steering=torch.nn.functional.smooth_l1_loss(distribution.steer.mean[:,0],by[:,0],reduction='none',beta=.1)
                throttle_on=(by[:,1]>.03).float();brake_on=(by[:,2]>.03).float()
                throttle=-distribution.throttle_gate.log_prob(throttle_on)
                brake=-distribution.brake_gate.log_prob(brake_on)
                throttle=throttle+10*throttle_on*(distribution.throttle.mean-by[:,1])**2
                brake=brake+10*brake_on*(distribution.brake.mean-by[:,2])**2
                # Emphasize genuine braking transitions without oversampling all stationary stops.
                brake_weight=torch.where(by[:,2]>.1,8.,1.)
                loss=((50*steering+throttle+brake*brake_weight)*bw).mean()
                optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(parameters,1.);optimizer.step()
            model.policy.set_training_mode(False)
            metrics=offline(model,vx,vy);history.append(dict(epoch=epoch,**metrics))
            dump(root/'bc-history.json',history)
            dump(root/'status.json',dict(phase='imitation_learning',epoch=epoch,epochs=args.epochs,validation=metrics))
            print(f'BC {epoch}: val MAE {metrics["mae"]}; restart {metrics["restart"]}',flush=True)
            if epoch%20==0 or epoch==args.epochs:
                model.save(root/f'bc-epoch-{epoch}.zip')
                episodes=run_scenarios(env,validation,root/f'bc-validation-{epoch}',model,model_id=f'direct BC epoch {epoch}')
                if rank(episodes)>best:
                    best=rank(episodes);selected_epoch=epoch;model.save(root/'bc-best.zip')
                dump(root/'bc-selection.json',dict(epoch=selected_epoch,rank=list(best),selection='validation routes08/09 only'))
        model=PPO.load(root/'bc-best.zip',env=env,device='cpu')
        train_result=run_scenarios(env,training_check,root/'bc-training-check',model,model_id='direct BC')
        report=dict(driver='direct learned steering, throttle, brake',data_drives=len(audit),
                    bc_selected_epoch=selected_epoch,bc_training=aggregate(train_result),checkpoints={})
        dump(root/'direct-report.json',report)
        if args.bc_only:
            dump(root/'status.json',dict(phase='bc_complete',root=str(root.resolve())));return
        # Fresh critic/optimizer; transfer the BC actor and its fixed input normalization.
        rl=make_direct_model(env,seed=1)
        rl.policy.features_extractor.load_state_dict(model.policy.features_extractor.state_dict())
        rl.policy.mlp_extractor.policy_net.load_state_dict(model.policy.mlp_extractor.policy_net.state_dict())
        rl.policy.action_net.load_state_dict(model.policy.action_net.state_dict())
        rl.set_imitation_anchor(model.policy,x,y,w)
        dump(root/'rl-method.json',dict(algorithm='PPO with training-only BC-reference and imitation regularization',
                                      reference=str((root/'bc-best.zip').resolve()),**rl.anchor_contract,
                                      inference='Single direct learned actor; reference never supplies actions'))
        obs,_=env.reset(seed=0)
        np.testing.assert_allclose(rl.predict(obs,deterministic=True)[0],model.predict(obs,deterministic=True)[0],atol=1e-6)
        rl.save(root/'ppo-initial.zip')
        for steps in (50000,100000,200000):
            rl.set_env(env,force_reset=True)
            rl.learn(total_timesteps=steps-rl.num_timesteps,reset_num_timesteps=False,callback=Progress(root,started))
            assert rl.num_timesteps==steps
            rl.save(root/f'ppo-{steps}.zip')
            dump(root/'status.json',dict(phase='checkpoint_validation',steps=steps))
            episodes=run_scenarios(env,validation,root/f'ppo-validation-{steps}',rl,model_id=f'direct PPO {steps}')
            report['checkpoints'][str(steps)]=aggregate(episodes)
            dump(root/'direct-report.json',report)
        heldout=[s for s in manifest['scenarios'] if s['split']=='evaluation']
        report['bc_evaluation']=aggregate(run_scenarios(env,heldout,root/'eval-bc',model,model_id='direct BC'))
        report['ppo_evaluation']=aggregate(run_scenarios(env,heldout,root/'eval-ppo',rl,model_id='direct PPO 200000'))
        report['rl_steps']=rl.num_timesteps
        report['limitations']=['State-based inputs, not camera perception.','Same town/shared roads; not unseen-road generalization.',
                              'Forward-only autonomous controls; human reverse samples excluded.','Prior experiments have used the same held-out evaluation routes.']
        dump(root/'direct-report.json',report)
        dump(root/'status.json',dict(phase='complete',steps=rl.num_timesteps,wall_seconds=time.monotonic()-started))
        print('DIRECT COMPLETE:',report,flush=True)
    except BaseException as exc:
        dump(root/'status.json',dict(phase='failed',error=str(exc)))
        raise
    finally:env.close()


if __name__=='__main__':main()
