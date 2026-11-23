"""Verify PilotNet labels, route isolation, selected checkpoint and saved predictions."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .fusion_pilotnet import FusionPilotNet as PilotNet, navigation_input, NAV_INDICES
from .train_pilotnet import metrics
from .core import dump


def verify(run):
    audit=json.loads((run/'data-audit.json').read_text())
    assert audit['training_routes']==[f'route-{i:02d}' for i in range(8)]
    assert audit['validation_routes']==['route-08','route-09'] and not audit['route_overlap']
    z=np.load(run/'labels-and-splits.npz');labels=z['targets'];train=z['train'];val=z['validation']
    assert not set(train)&set(val)
    nav=np.load(run/'navigation.npy')
    assert nav.shape==(len(labels),13)
    assert audit['navigation_observation_indices']==list(NAV_INDICES)
    index=[json.loads(line) for line in (run/'sample-index.jsonl').open()]
    assert len(index)==len(labels)
    by_drive={}
    for i,r in enumerate(index):by_drive.setdefault(r['scenario'],[]).append((i,r))
    checked=0
    for drive in audit['drives']:
        source=json.loads(Path(drive['source']).read_text());rows=source['transitions']
        for i,r in by_drive[drive['scenario']]:
            row=rows[r['source_transition_index']]
            expected=np.asarray([row['action'][0],row['raw_throttle'],row['raw_brake']],dtype=np.float32)
            assert np.array_equal(expected,labels[i]),(i,'Control label mismatch')
            assert np.array_equal(navigation_input(row['observation']),nav[i]),(i,'Navigation alignment mismatch')
            assert r['route']==drive['route'] and r['split']==drive['split']
            checked+=1
    checkpoint=torch.load(run/'best.pt',map_location='cpu',weights_only=False)
    model=PilotNet();model.load_state_dict(checkpoint['model']);model.eval()
    assert all(torch.isfinite(p).all() for p in model.parameters())
    history=json.loads((run/'history.json').read_text());selected=min(history,key=lambda h:h['validation']['overall_mse'])
    assert checkpoint['epoch']==selected['epoch']
    saved=np.load(run/'validation-predictions.npz');assert np.array_equal(saved['sample_indices'],val)
    assert np.array_equal(saved['targets'],labels[val])
    cache=np.load(run/'images-rgb-66x200.npy',mmap_mode='r');positions=np.linspace(0,len(val)-1,32,dtype=int)
    with torch.no_grad():pred=model((torch.from_numpy(cache[val[positions]].copy()),torch.from_numpy(nav[val[positions]].copy()))).numpy()
    assert np.allclose(pred,saved['predictions'][positions],atol=5e-4),np.abs(pred-saved['predictions'][positions]).max()
    clipped=saved['predictions'].copy();clipped[:,0]=np.clip(clipped[:,0],-1,1);clipped[:,1:]=np.clip(clipped[:,1:],0,1)
    assert np.all(saved['predictions'][:,1]*saved['predictions'][:,2]==0), 'Conflicting pedals'
    result=dict(passed=True, navigation_source_alignment=True,navigation_input_indices=list(NAV_INDICES),no_simultaneous_pedals=True,labels_checked_against_original_controls=checked,training_images=len(train),validation_images=len(val),
      training_routes=audit['training_routes'],validation_routes=audit['validation_routes'],route_overlap=[],
      checkpoint_epoch=checkpoint['epoch'],checkpoint_weights_finite=True,checkpoint_predictions_match=True,checkpoint_prediction_check='32 evenly spaced validation frames; CPU vs CUDA tolerance 0.0005',max_checkpoint_prediction_difference=float(np.abs(pred-saved['predictions'][positions]).max()),
      clipped_validation=metrics(clipped,saved['targets']),raw_validation=metrics(saved['predictions'],saved['targets']))
    dump(run/'verification.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True,type=Path);args=parser.parse_args();verify(args.run)
