"""Read-only model/split checks, plus a final validation-based checkpoint selection."""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
import torch
from stable_baselines3 import PPO
from .core import dump,read_manifest
from .metrics import aggregate,rank


def completed_episodes(directory,manifest):
    run=json.loads((directory/'run.json').read_text())
    assert run['complete'] and run['manifest_sha256']==manifest['sha256']
    episodes=json.loads((directory/'episodes.json').read_text())
    assert len(episodes)==6 and len({e['scenario_id'] for e in episodes})==6
    return episodes


def verify(root,final=False):
    torch.set_num_threads(2)
    manifest=read_manifest(root/'manifest.json')
    bc=PPO.load(root/'bc-best.zip',device='cpu')
    initial=PPO.load(root/'ppo-initial.zip',device='cpu')
    rng=np.random.default_rng(7)
    x=rng.uniform(-1,1,(64,31)).astype(np.float32)
    np.testing.assert_allclose(bc.predict(x,deterministic=True)[0],initial.predict(x,deterministic=True)[0],atol=1e-6)
    source=json.loads((root/'bc-source.json').read_text()) if (root/'bc-source.json').exists() else None
    epoch=json.loads((root/'bc-selection.json').read_text())['epoch'] if source is None else 'restored'
    baseline=completed_episodes(root/f'bc-validation-{epoch}',manifest)
    result=dict(bc_validation=aggregate(baseline),initial_actor_matches_bc=True,checkpoints={})
    keys=[k for k,v in initial.policy.state_dict().items() if k.startswith(('mlp_extractor.policy_net','action_net')) and v.dtype.is_floating_point]
    ranked=[]
    for steps in (50000,100000,200000):
        path=root/f'ppo-{steps}.zip'
        if not path.exists():continue
        model=PPO.load(path,device='cpu')
        assert model.num_timesteps==steps
        assert not hasattr(model,'_bc_reference'),'Training reference leaked into inference checkpoint'
        assert all(torch.isfinite(p).all() for p in model.policy.parameters())
        assert np.array_equal(model.action_space.low,[-1,0,0])
        assert model.anchor_updates==steps//1000*20
        obs=torch.tensor(x,requires_grad=True)
        dist=model.policy.get_distribution(obs)
        (dist.steer.mean.sum()+dist.throttle_gate.logits.sum()+dist.brake_gate.logits.sum()+
         dist.throttle.mean.sum()+dist.brake.mean.sum()).backward()
        assert torch.all(obs.grad[:,[25,26,29,30]]==0)
        delta=sum(float(((initial.policy.state_dict()[k]-model.policy.state_dict()[k])**2).sum()) for k in keys)**.5
        assert delta>0
        checked=dict(steps=steps,actor_weight_l2_change=delta,finite=True,actor_history_and_motion_gradients_zero=True,
                     training_reference_excluded_from_inference=True,anchor_updates=model.anchor_updates,
                     anchor_stats=model.last_anchor_stats)
        directory=root/f'ppo-validation-{steps}'
        if (directory/'run.json').exists() and json.loads((directory/'run.json').read_text()).get('complete'):
            episodes=completed_episodes(directory,manifest)
            assert [(e['scenario_id'],e['seed']) for e in baseline]==[(e['scenario_id'],e['seed']) for e in episodes]
            checked['validation']=aggregate(episodes);ranked.append((rank(episodes),steps,path))
        result['checkpoints'][str(steps)]=checked
    if final:
        assert json.loads((root/'status.json').read_text())['phase']=='complete'
        assert set(result['checkpoints'])=={'50000','100000','200000'} and len(ranked)==3
        b=completed_episodes(root/'eval-bc',manifest);p=completed_episodes(root/'eval-ppo',manifest)
        assert [(e['scenario_id'],e['seed']) for e in b]==[(e['scenario_id'],e['seed']) for e in p]
        result.update(bc_evaluation=aggregate(b),ppo_evaluation=aggregate(p))
        _,steps,path=max(ranked)
        shutil.copyfile(path,root/'ppo-best-validation.zip')
        result['best_rl_validation_steps']=steps
        result['selection_basis']='Validation only; final evaluation did not select checkpoints.'
    dump(root/'verification.json',result)
    print(json.dumps(result,indent=2))
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True,type=Path)
    parser.add_argument('--final',action='store_true');args=parser.parse_args()
    verify(args.run,args.final)


if __name__=='__main__':main()
