"""Verify a completed SAC experiment without taking ownership of CARLA."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import SAC
from .core import dump,read_manifest


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True);args=parser.parse_args()
    root=args.run;torch.set_num_threads(2)
    status=json.loads((root/'status.json').read_text());assert status['phase']=='complete'
    manifest=read_manifest(root/'manifest.json');audit=json.loads((root/'data-audit.json').read_text())
    assert audit['source_episode_count']==64 and all(e['replay_rows']>0 for e in audit['episodes'])
    assert not any(e['bc_samples'] and not e['accepted'] for e in audit['episodes'])
    assert not any(e['scenario']['route_id'] in ('route-10','route-11') for e in audit['episodes'])
    assert any(e['scenario']['route_id'] in ('route-08','route-09') for e in audit['episodes'])
    bc=SAC.load(root/'bc-best.zip',device='cpu');initial=SAC.load(root/'sac-initial.zip',device='cpu')
    x=np.random.default_rng(9).uniform(-1,1,(64,29)).astype(np.float32)
    np.testing.assert_allclose(bc.predict(x,deterministic=True)[0],initial.predict(x,deterministic=True)[0],atol=1e-6)
    selection=json.loads((root/'bc-selection.json').read_text())
    baseline=json.loads((root/f'bc-epoch-{selection["epoch"]}-validation/episodes.json').read_text())
    checks={}
    for steps in (50000,100000,200000):
        model=SAC.load(root/f'sac-{steps}.zip',device='cpu');assert model.num_timesteps==steps
        assert model.observation_space.shape==(29,) and model.action_space.shape==(2,)
        assert all(torch.isfinite(p).all() for p in model.policy.parameters())
        probe=torch.tensor(x,requires_grad=True);model.actor(probe,deterministic=True).sum().backward()
        assert torch.all(probe.grad[:,25:27]==0)
        episodes=json.loads((root/f'sac-{steps}-validation/episodes.json').read_text())
        run=json.loads((root/f'sac-{steps}-validation/run.json').read_text())
        assert run['complete'] and run['manifest_sha256']==manifest['sha256']
        assert len(episodes)==6
        assert [(e['scenario_id'],e['seed']) for e in episodes]==[(e['scenario_id'],e['seed']) for e in baseline]
        delta=sum(float(((initial.actor.state_dict()[k]-v)**2).sum()) for k,v in model.actor.state_dict().items() if v.dtype.is_floating_point)**.5
        assert delta>0
        checks[str(steps)]=dict(actor_weight_l2_change=delta,finite=True,previous_control_gradients_zero=True,
                               episodes=len(episodes),successes=sum(e['success'] for e in episodes))
    arrays=np.load(root/'prepared_data.npz');model.load_replay_buffer(root/'replay-200000.pkl')
    n=audit['replay_rows'];assert model.replay_buffer.size()==n+200000
    np.testing.assert_array_equal(model.replay_buffer.observations[:n,0],arrays['observations'])
    np.testing.assert_array_equal(model.replay_buffer.next_observations[:n,0],arrays['next_observations'])
    np.testing.assert_array_equal(model.replay_buffer.actions[:n,0],arrays['actions'])
    np.testing.assert_array_equal(model.replay_buffer.dones[:n,0],arrays['dones'])
    np.testing.assert_array_equal(model.replay_buffer.timeouts[:n,0],arrays['timeouts'])
    b=json.loads((root/'final-bc/episodes.json').read_text());s=json.loads((root/'final-sac/episodes.json').read_text())
    assert len(b)==len(s)==6
    assert [(e['scenario_id'],e['seed']) for e in b]==[(e['scenario_id'],e['seed']) for e in s]
    result=dict(complete=True,online_steps=200000,offline_rows=n,replay_size=model.replay_buffer.size(),
                all64_episodes_contributed=True,failed_actions_excluded_from_bc=True,
                original_replay_prefix_preserved=True,initial_actor_matches_bc=True,
                routes08_09_seen_by_sac=True,routes10_11_excluded_from_updates=True,checkpoints=checks)
    dump(root/'verification.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
