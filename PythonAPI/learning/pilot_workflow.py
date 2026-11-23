"""Audited 20+3 human-data pilot: BC -> 4096 PPO steps -> matched evaluation."""
import copy
import argparse
from datetime import datetime
import json
from pathlib import Path
import time
import numpy as np
import torch
from stable_baselines3 import PPO
from .core import dump,read_manifest
from .state_env import FEATURES,StateDrivingEnv
from .state_workflow import load_demonstrations,train_bc,train_rl,run_scenarios
from .metrics import aggregate,rank

PRIMARY=Path('learning/artifacts/activities/human-sim-parking')
MANIFEST=Path('learning/artifacts/activities/benchmark-parking.json')
SUPPLEMENTS=[(Path('learning/artifacts/state/human-sim'),Path('learning/artifacts/state/benchmark.json')),
             (Path('learning/artifacts/parking/human-sim-reverse'),Path('learning/artifacts/parking/benchmark-reverse.json'))]


def accepted_inventory(root):
    result=[]
    for path in sorted(root.glob('*-transitions.json')):
        data=json.loads(path.read_text())
        if data.get('accepted'):
            result.append(dict(file=str(path.resolve()),scenario=data['scenario'],manifest_sha256=data['manifest_sha256'],
                               transitions=len(data['transitions']),recovered_from=data.get('recovered_from')))
    return result


def prepare_data():
    manifest=read_manifest(MANIFEST)
    validation_routes=('route-05',)
    inventory=accepted_inventory(PRIMARY)
    pools=load_demonstrations(PRIMARY,manifest,'human_sim',validation_routes=validation_routes)
    provenance=dict(primary_manifest=str(MANIFEST.resolve()),primary_sha256=manifest['sha256'],
                    primary_accepted=inventory,offline_validation_routes=list(validation_routes),
                    note='All primary route-05 demonstrations are withheld from BC gradients. Supplemental sources retain their original manifests and enter training only.',
                    supplements=[])
    for root,manifest_path in SUPPLEMENTS:
        original=read_manifest(manifest_path)
        original_pools=load_demonstrations(root,original,'human_sim',require_validation=False)
        if original['features']==manifest['features']:
            converted=copy.deepcopy(original_pools['train'])
            conversion='Identical feature/action semantics; source manifest retained in provenance.'
        elif original['features']==FEATURES and manifest['features']==FEATURES+['signed_speed/15','reverse_engaged']:
            converted=copy.deepcopy(original_pools['train'])
            for row in converted:
                for key in ('observation','next_observation'):
                    row[key]=row[key]+[row[key][0],0.]
                row['action']=row['action']+[1.]
            conversion='Original controller was forward-only: signed speed equals speed, reverse=false, requested gear=forward.'
        else:
            raise ValueError('Supplement feature semantics are incompatible')
        for row in converted:
            assert len(row['observation'])==len(row['next_observation'])==len(manifest['features'])
            assert len(row['action'])==3 and np.isfinite(row['action']).all()
        pools['train'].extend(converted)
        provenance['supplements'].append(dict(manifest=str(manifest_path.resolve()),manifest_sha256=original['sha256'],
                                              accepted=accepted_inventory(root),conversion=conversion,training_transitions=len(converted)))
    provenance.update(training_transitions=len(pools['train']),validation_transitions=len(pools['validation']),
                      total_kept_drives=len(inventory)+sum(len(s['accepted']) for s in provenance['supplements']))
    return pools,provenance


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--no-previous-controls',action='store_true',default=True)
    parser.add_argument('--legacy-previous-controls',dest='no_previous_controls',action='store_false',help='Reproduce the original control-history baseline explicitly')
    args=parser.parse_args()
    torch.set_num_threads(2)
    output=Path('learning/artifacts/activities')/(('pilot-no-history-' if args.no_previous_controls else 'pilot-')+'20261122-'+datetime.now().strftime('%H%M%S'))
    output.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    def phase(name,**values):
        dump(output/'status.json',dict(phase=name,wall_seconds=time.monotonic()-started,**values))
        print('PILOT PHASE:',name,flush=True)
    print('PILOT OUTPUT:',output.resolve(),flush=True)
    pools,provenance=prepare_data()
    provenance['exclude_previous_controls']=args.no_previous_controls
    if args.no_previous_controls:
        original=json.loads(Path('learning/artifacts/activities/pilot-20261122-023514/dataset-provenance.json').read_text())
        current_files={d['file'] for d in provenance['primary_accepted']}
        old_files={d['file'] for d in original['primary_accepted']}
        if current_files!=old_files or provenance['training_transitions']!=original['training_transitions'] or provenance['validation_transitions']!=original['validation_transitions']:
            raise ValueError('Dataset changed; freeze the same original split before comparing')
    dump(output/'dataset-provenance.json',provenance)
    print('AUDIT:',provenance['total_kept_drives'],'kept drives;',len(pools['train']),'training transitions;',len(pools['validation']),'offline-validation transitions',flush=True)
    env=None
    try:
        env=StateDrivingEnv(MANIFEST)
        phase('imitation_learning')
        train_bc(env,PRIMARY,output/'bc',epochs=20,seed=0,source='human_sim',prepared_pools=pools,provenance=provenance,exclude_previous_controls=args.no_previous_controls)
        phase('reinforcement_learning',steps=4096)
        train_rl(env,output/'ppo',bc=output/'bc/best.zip',seed=0,steps=4096)
        # The 4096-step endpoint is fixed in advance; never select using held-out evaluation.
        phase('held_out_evaluation')
        scenarios=[s for s in env.benchmark['scenarios'] if s['split']=='evaluation']
        bc=PPO.load(output/'bc/best.zip',device='cpu')
        bc_episodes=run_scenarios(env,scenarios,output/'eval-bc',bc,model_id='BC selected by validation')
        ppo=PPO.load(output/'ppo/last.zip',device='cpu')
        ppo_episodes=run_scenarios(env,scenarios,output/'eval-ppo',ppo,model_id='PPO fixed 4096-step endpoint')
        report=dict(exclude_previous_controls=args.no_previous_controls,total_kept_drives=provenance['total_kept_drives'],training_transitions=len(pools['train']),
                    validation_transitions=len(pools['validation']),bc=aggregate(bc_episodes),ppo=aggregate(ppo_episodes),
                    rl_steps=json.loads((output/'ppo/state.json').read_text())['timesteps'],
                    bc_checkpoint=str((output/'bc/best.zip').resolve()),ppo_checkpoint=str((output/'ppo/last.zip').resolve()),
                    limitations=['Short execution pilot, not evidence of a competent driver.',
                                 'Only three primary route-05 drives supply offline validation; designated validation routes select checkpoints online.',
                                 'Older road and short-parking examples are supplemental training only; routes/tasks differ.',
                                 'Routes share roads and a parking lot; six evaluation scenarios are a small pilot.'])
        if args.no_previous_controls:
            baseline=json.loads(Path('learning/artifacts/activities/pilot-20261122-023514/pilot-report.json').read_text())
            report['baseline_comparison']={kind:dict(previous_success_rate=baseline[kind]['success_rate'],current_success_rate=report[kind]['success_rate'],previous_mean_completion=baseline[kind]['mean_completion'],current_mean_completion=report[kind]['mean_completion']) for kind in ('bc','ppo')}
        dump(output/'pilot-report.json',report)
        phase('complete',report=str((output/'pilot-report.json').resolve()))
        print('PILOT COMPLETE:',json.dumps(report),flush=True)
    except BaseException as exc:
        phase('failed',error=str(exc))
        raise
    finally:
        if env:env.close()


if __name__=='__main__':main()
