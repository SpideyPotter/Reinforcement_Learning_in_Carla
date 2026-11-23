"""Three scratch SAC seeds versus three BC-initialized SAC seeds (one existing).

Five new runs, 200k online steps each; original reward/settings and all64 BC replay.
No image input. Run sequentially because CARLA has one synchronous clock owner.
"""
import argparse
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np
import torch
from stable_baselines3 import SAC
from .bc_sac import SACDrivingEnv,make_sac,prefill,warm_critic
from .bc_sac_workflow import save_pair,Progress,evaluate_or_read
from .core import dump,read_manifest
from .metrics import aggregate,summarize_episode
from .score_sac_destination import score

ORIGINAL=Path('learning/artifacts/activities/bc-sac-20261122-155742')
JOBS=[('scratch',1),('bc_sac',2),('scratch',2),('bc_sac',3),('scratch',3)]


def run_one(root,condition,seed):
    root.mkdir(parents=True,exist_ok=True);env=None;model=None;started=time.monotonic()
    def phase(name,**extra):
        dump(root/'status.json',dict(phase=name,condition=condition,seed=seed,pid=os.getpid(),wall_seconds=time.monotonic()-started,**extra))
        print(condition,seed,name,extra,flush=True)
    try:
        torch.set_num_threads(2);torch.manual_seed(seed);np.random.seed(seed)
        if (root/'status.json').exists() and json.loads((root/'status.json').read_text()).get('phase')=='complete':return
        manifest=read_manifest(ORIGINAL/'manifest.json')
        if not (root/'manifest.json').exists():shutil.copy2(ORIGINAL/'manifest.json',root/'manifest.json')
        assert read_manifest(root/'manifest.json')['sha256']==manifest['sha256']
        train=[s for s in manifest['scenarios'] if s['split']=='train']
        assert len(train)==24 and {s['route_id'] for s in train}=={f'route-{i:02d}' for i in range(8)}
        checks=[s for s in manifest['scenarios'] if s['split']=='validation']
        heldout=[s for s in manifest['scenarios'] if s['split']=='evaluation']
        assert len(checks)==6 and len(heldout)==6
        phase('connecting');env=SACDrivingEnv(root/'manifest.json')
        if (root/'checkpoint.json').exists():
            cp=json.loads((root/'checkpoint.json').read_text());model=SAC.load(root/cp['model'],env=env,device='cpu');model.load_replay_buffer(root/cp['replay'])
            assert model.num_timesteps==cp['steps'] and model.replay_buffer.size()==cp['replay_size']
            phase('resumed',steps=model.num_timesteps)
        else:
            # Loading a saved SB3 model resets global RNGs. Load BC first, then seed the new SAC.
            bc=SAC.load(ORIGINAL/'bc-best.zip',device='cpu') if condition=='bc_sac' else None
            model=make_sac(env,seed=seed)
            initialization=dict(condition=condition,seed=seed,online_steps=0,learning_starts=model.learning_starts,
              network=[29,256,256,2],previous_controls_masked=True,human_replay_rows=0,critic_warmup_updates=0,
              reward='Unchanged original SACDrivingEnv and original strict-parking training manifest',
              observations='29 state features, no images')
            if condition=='bc_sac':
                phase('bc_initialization')
                model.actor.load_state_dict(bc.actor.state_dict())
                for critic in (model.critic,model.critic_target):critic.features_extractor.load_state_dict(bc.actor.features_extractor.state_dict())
                arrays=dict(np.load(ORIGINAL/'prepared_data.npz'))
                probe=arrays['observations'][arrays['bc_train'][:128]]
                np.testing.assert_allclose(bc.predict(probe,deterministic=True)[0],model.predict(probe,deterministic=True)[0],atol=1e-6)
                phase('replay_prefill');count=prefill(model,arrays);assert count==119606
                phase('critic_warmup',updates=2000);loss=warm_critic(model,2000)
                np.testing.assert_allclose(bc.predict(probe,deterministic=True)[0],model.predict(probe,deterministic=True)[0],atol=1e-6)
                initialization.update(human_replay_rows=count,critic_warmup_updates=2000,actor_matches_original_bc=True,
                   critic_warmup_preserved_actor=True,final_warmup_loss=loss,
                   bc_checkpoint_sha256=hashlib.sha256((ORIGINAL/'bc-best.zip').read_bytes()).hexdigest())
                del arrays,bc;gc.collect()
            else:
                assert model.replay_buffer.size()==0 and model.num_timesteps==0
                assert torch.equal(model.actor.features_extractor.mean,torch.zeros(29))
                initialization.update(random_actor=True,fresh_critics=True,empty_replay=True,human_data_loaded=False)
            dump(root/'initialization.json',initialization);save_pair(model,root,'initial')
            dump(root/'sac-settings.json',dict(learning_rate=model.learning_rate,batch_size=model.batch_size,
                buffer_size=model.buffer_size,learning_starts=model.learning_starts,tau=model.tau,gamma=model.gamma,
                train_freq=str(model.train_freq),gradient_steps=model.gradient_steps,target_entropy=model.target_entropy,
                ent_coef=str(model.ent_coef),seed=seed,policy_kwargs=str(model.policy_kwargs)))
        for target in (50000,100000,200000):
            if model.num_timesteps<target:
                phase('training',steps=model.num_timesteps,target_steps=target)
                model.set_env(env,force_reset=True)
                model.learn(target-model.num_timesteps,reset_num_timesteps=False,callback=Progress(root,started),log_interval=100)
                assert model.num_timesteps==target;save_pair(model,root,str(target))
            if (root/f'sac-{target}.zip').exists():
                candidate=model if model.num_timesteps==target else SAC.load(root/f'sac-{target}.zip',device='cpu')
                phase('validation',steps=target)
                evaluate_or_read(env,checks,root/f'sac-{target}-validation',candidate,f'{condition} seed{seed} SAC{target}')
        phase('heldout_evaluation',steps=model.num_timesteps)
        evaluate_or_read(env,heldout,root/'final-sac',model,f'{condition} seed{seed} SAC200k heldout10/11')
        dump(root/'report.json',dict(condition=condition,seed=seed,online_steps=model.num_timesteps,
             final=aggregate(json.loads((root/'final-sac/episodes.json').read_text()))))
        phase('complete',steps=model.num_timesteps)
    except BaseException as exc:
        if model is not None:
            try:save_pair(model,root,'interrupted')
            except Exception:pass
        phase('failed',error=str(exc));raise
    finally:
        if env:env.close()


def group_metrics(directory,goal):
    episodes=json.loads((directory/'episodes.json').read_text());rescored=[]
    if goal=='strict_parking':return aggregate(episodes)
    for e in episodes:
        rows=json.loads((directory/(e['scenario_id']+'-telemetry.json')).read_text());scored=score(rows)
        if scored['success']:
            rows=[r for r in rows if r['elapsed_s']<=scored['arrival_time_s']];rows[-1]=dict(rows[-1],outcome='success')
        scenario=dict(id=e['scenario_id'],kind=e['scenario_kind'],seed=e['seed'])
        rescored.append(summarize_episode(rows,scenario,e['model']))
    return aggregate(rescored)


def summarize(batch):
    result=dict(complete=True,conditions={},primary_goal='destination_stop',strict_parking_also_reported=True,
      notice='BC arms reuse the same BC checkpoint and all64 human replay. Only RL seeds vary. Routes08/09 are seen by BC-arm replay. Routes10/11 are excluded from all learning.',
      interpretation='Measures the combined value of BC initialization, demonstration replay, normalization learned during BC and critic warmup; not BC initialization alone.')
    for condition in ('scratch','bc_sac'):
        directories=[batch/f'{condition}-seed-{s}' for s in (1,2,3)]
        if condition=='bc_sac':directories[0]=ORIGINAL
        seeds=[]
        for seed,directory in enumerate(directories,1):
            assert SAC.load(directory/'sac-200000.zip',device='cpu').num_timesteps==200000
            for suffix in ('sac-50000-validation','sac-100000-validation','sac-200000-validation','final-sac'):
                assert json.loads((directory/suffix/'run.json').read_text())['complete']
            values={goal:{tag:group_metrics(directory/subdir,goal) for tag,subdir in [('50000','sac-50000-validation'),('100000','sac-100000-validation'),('200000','sac-200000-validation'),('heldout10_11','final-sac')]} for goal in ('destination_stop','strict_parking')}
            seeds.append(dict(seed=seed,directory=str(directory.resolve()),metrics=values))
        statistics={}
        for goal in ('destination_stop','strict_parking'):
            statistics[goal]={}
            for tag in ('50000','100000','200000','heldout10_11'):
                stats={}
                for metric in ('mean_completion','success_rate','collisions_per_km'):
                    values=[s['metrics'][goal][tag][metric] for s in seeds]
                    present=[v for v in values if v is not None]
                    stats[metric]=dict(mean=float(np.mean(present)) if present else None,min=min(present) if present else None,max=max(present) if present else None,per_seed=values,defined_seeds=len(present))
                statistics[goal][tag]=stats
        result['conditions'][condition]=dict(seeds=seeds,statistics=statistics)
    dump(batch/'comparison.json',result)
    lines=['# SAC scratch versus BC to SAC: three seeds per condition','',result['notice'],'',result['interpretation'],'',
      'Each seed receives 200,000 online steps, the same original reward and SAC settings, training on the 24 route00–07 scenarios. Checks at 50k/100k/200k use routes08–09; the final six episodes use routes10–11. Success below uses the previously accepted destination-stop criterion; original strict-parking metrics are retained in comparison.json. Statistics are unweighted means across three seeds; min–max is seed variation, not a confidence interval.','']
    for condition in ('scratch','bc_sac'):
        lines += [f'## {condition}','']
        for tag in ('50000','100000','200000','heldout10_11'):
            d=result['conditions'][condition]['statistics']['destination_stop'][tag]
            def fmt(key,scale=1):
                s=d[key]
                return 'undefined' if s['mean'] is None else f"{s['mean']*scale:.3f} ({s['min']*scale:.3f}–{s['max']*scale:.3f})"
            lines += [f"- {tag}: completion {fmt('mean_completion',100)}%; success {fmt('success_rate',100)}%; collisions/km {fmt('collisions_per_km')}."]
        lines += ['']
    (batch/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--condition',choices=['scratch','bc_sac']);p.add_argument('--seed',type=int);args=p.parse_args()
    if args.condition:return run_one(args.out,args.condition,args.seed)
    batch=args.out;batch.mkdir(parents=True,exist_ok=True)
    plan=dict(jobs=[dict(condition=c,seed=s) for c,s in JOBS],original_bc_seed1=str(ORIGINAL.resolve()),target_online_steps_per_run=200000,
         evaluation_steps=[50000,100000,200000],training_routes=list(range(8)),training_scenarios=24,validation_routes=[8,9],heldout_routes=[10,11],
         scratch='Random actor, fresh critics, empty replay, no human data and no warmup; original learning_starts=0 retained',
         bc_sac='Reuse original BC actor and fitted normalization; fresh seeded critics; all64 replay,119606 rows;2000 critic-only warmup updates',
         goal='Original training and strict evaluation unchanged. Destination-stop and strict-parking scores both reported.',
         referenced_equation_notice='Eq6.1/Table6.3 text not found locally; executable original implementation and source hashes are frozen instead.')
    dump(batch/'plan.json',plan)
    snapshot=batch/'code';snapshot.mkdir(exist_ok=True)
    hashes={}
    for name in ('sac_seed_study.py','bc_sac.py','bc_sac_workflow.py','state_env.py','environment.py','core.py','metrics.py','score_sac_destination.py','signal_features.py','signal_timing.py'):
        path=Path(__file__).with_name(name);shutil.copy2(path,snapshot/name);hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
    dump(batch/'source-hashes.json',hashes)
    completed=[];started=time.monotonic()
    for condition,seed in JOBS:
        directory=batch/f'{condition}-seed-{seed}'
        dump(batch/'status.json',dict(phase='running',pid=os.getpid(),active_condition=condition,active_seed=seed,completed_jobs=completed,total_new_jobs=5,wall_seconds=time.monotonic()-started))
        with (batch/f'{condition}-seed-{seed}.stdout.log').open('a') as stdout,(batch/f'{condition}-seed-{seed}.stderr.log').open('a') as stderr:
            run=subprocess.run([sys.executable,'-u','-m','learning.sac_seed_study','--out',str(directory),'--condition',condition,'--seed',str(seed)],stdout=stdout,stderr=stderr)
        if run.returncode:
            dump(batch/'status.json',dict(phase='failed',condition=condition,seed=seed,exit_code=run.returncode,completed_jobs=completed));raise RuntimeError(f'{condition} seed{seed} failed; paired checkpoints preserved for resume')
        completed.append(dict(condition=condition,seed=seed))
    summarize(batch);dump(batch/'status.json',dict(phase='complete',completed_jobs=completed,total_new_jobs=5,wall_seconds=time.monotonic()-started))


if __name__=='__main__':main()
