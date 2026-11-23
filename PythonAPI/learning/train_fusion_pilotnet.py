"""Audited image-only imitation learning with entire routes 08/09 held out."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import time
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset,DataLoader,WeightedRandomSampler
from .core import dump
from .fusion_pilotnet import FusionPilotNet as PilotNet, navigation_input, NAV_NAMES, NAV_INDICES


class CameraData(Dataset):
    def __init__(self,cache,indices,labels,nav):
        self.images=np.load(cache,mmap_mode='r');self.indices=indices;self.labels=labels;self.nav=nav
    def __len__(self):return len(self.indices)
    def __getitem__(self,index):
        i=self.indices[index]
        return (torch.from_numpy(self.images[i].copy()),torch.from_numpy(self.nav[i])),torch.from_numpy(self.labels[i]),int(i)


def route_split(route):
    if route in {f'route-{i:02d}' for i in range(8)}:return 'train'
    if route in ('route-08','route-09'):return 'validation'
    raise ValueError('Unexpected route: '+route)


def prepare(data_root,out,status,reuse_cache=None):
    records=[];drives=[];seen=set()
    results=json.loads((data_root/'batch-results.json').read_text())
    assert len(results)==30,'Expected 30 verified drives'
    flags=('all_images_decoded','source_actions_and_observations_unchanged','source_sha256_unchanged','all_frame_pairs_match','all_render_frame_ids_unique')
    for result in results:
        folder=Path(result['output']);meta=json.loads((folder/'metadata.json').read_text())
        verification=json.loads((folder/'verification.json').read_text())
        assert meta['complete'] and all(verification[k] for k in flags)
        source=Path(meta['source_file']);source_hash=hashlib.sha256(source.read_bytes()).hexdigest()
        assert source_hash==meta['source_sha256']
        scenario=meta['scenario'];route=scenario['route_id'];split=route_split(route)
        assert scenario['id'] not in seen;seen.add(scenario['id'])
        eligible=0
        with (folder/'transitions.jsonl').open() as f:
            for line in f:
                r=json.loads(line)
                if not r['training_eligible']:continue
                # Exclude reverse next states too; never train forward actuators across a direction switch.
                if r['next_observation'][28]>=.5:continue
                target=[r['action'][0],r['raw_throttle'],r['raw_brake']]
                assert np.isfinite(target).all() and -1<=target[0]<=1 and all(0<=x<=1 for x in target[1:])
                records.append(dict(image=str((folder/r['image']).resolve()),route=route,split=split,
                   scenario=scenario['id'],source_transition_index=r['source_transition_index'],target=target,nav=navigation_input(r['observation']).tolist()))
                eligible+=1
        drives.append(dict(scenario=scenario['id'],route=route,split=split,source=str(source),source_sha256=source_hash,eligible=eligible))
    train=[i for i,r in enumerate(records) if r['split']=='train'];val=[i for i,r in enumerate(records) if r['split']=='validation']
    assert len({r['scenario'] for r in records if r['split']=='train'})==24
    assert len({r['scenario'] for r in records if r['split']=='validation'})==6
    assert not {records[i]['route'] for i in train}&{records[i]['route'] for i in val}
    cache=out/'images-rgb-66x200.npy'
    if reuse_cache is not None:
        old_records=[json.loads(line) for line in (reuse_cache/'sample-index.jsonl').open()]
        assert len(old_records)==len(records)
        assert all(old['image']==new['image'] and old['route']==new['route'] and old['source_transition_index']==new['source_transition_index'] for old,new in zip(old_records,records)), 'Cache order differs'
        previous=np.load(reuse_cache/'images-rgb-66x200.npy',mmap_mode='r')
        assert previous.shape==(len(records),3,66,200) and previous.dtype==np.uint8
        del previous
        os.link(reuse_cache/'images-rgb-66x200.npy',cache)
        status('cache_reused',total_images=len(records),cache_source=str(reuse_cache))
    else:
        pixels=np.lib.format.open_memmap(cache,mode='w+',dtype=np.uint8,shape=(len(records),3,66,200))
        started=time.monotonic()
        for i,r in enumerate(records):
            with Image.open(r['image']) as image:
                pixels[i]=np.asarray(image.convert('RGB').resize((200,66),Image.Resampling.BILINEAR)).transpose(2,0,1)
            if (i+1)%2000==0:status('preprocessing',images=i+1,total_images=len(records),elapsed_seconds=time.monotonic()-started)
        pixels.flush();del pixels
    targets=np.asarray([r['target'] for r in records],dtype=np.float32)
    nav=np.asarray([r['nav'] for r in records],dtype=np.float32)
    np.save(out/'navigation.npy',nav)
    np.savez(out/'labels-and-splits.npz',targets=targets,train=train,validation=val)
    with (out/'sample-index.jsonl').open('w') as f:
        for r in records:f.write(json.dumps(r)+'\n')
    audit=dict(drives=drives,total_images=len(records),training_images=len(train),validation_images=len(val),
               training_routes=sorted({records[i]['route'] for i in train}),validation_routes=sorted({records[i]['route'] for i in val}),
               route_overlap=[],input='one RGB image plus speed and GPS/navigation only', navigation_features=list(NAV_NAMES),navigation_observation_indices=list(NAV_INDICES),
               labels=['normalized CARLA steer','raw_throttle (already normalized)','raw_brake (already normalized)'],
               preprocessing='full-frame RGB bilinear resize 640x360 -> 200x66, no crop',synthetic_reconstruction=True)
    dump(out/'data-audit.json',audit)
    return cache,targets,np.array(train),np.array(val),records,audit,nav


def metrics(pred,true):
    error=pred-true
    result={name:dict(mse=float((error[:,i]**2).mean()),mae=float(np.abs(error[:,i]).mean())) for i,name in enumerate(('steering','throttle','brake'))}
    brake=true[:,2]>.02;turn=np.abs(true[:,0])>.1
    result.update(overall_mse=float((error**2).mean()),turn_frames=int(turn.sum()),braking_frames=int(brake.sum()),
      turn_steering_mae=float(np.abs(error[turn,0]).mean()) if turn.any() else None,
      braking_brake_mae=float(np.abs(error[brake,2]).mean()) if brake.any() else None,
      simultaneous_throttle_brake_fraction=float(((pred[:,1]>.05)&(pred[:,2]>.05)).mean()))
    return result


@torch.no_grad()
def evaluate(model,loader,device):
    model.eval();pred=[];truth=[];indices=[]
    for x,y,i in loader:
        pred.append(model(tuple(t.to(device) for t in x)).cpu().numpy());truth.append(y.numpy());indices.append(i.numpy())
    return np.concatenate(pred),np.concatenate(truth),np.concatenate(indices)


def train(args):
    out=args.out;out.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    def status(phase,**extra):
        entry=dict(phase=phase,pid=os.getpid(),wall_seconds=time.monotonic()-start,updated_at=datetime.now().astimezone().isoformat(),**extra)
        dump(out/'status.json',entry);print(json.dumps(entry),flush=True)
    try:
        torch.set_num_threads(4);torch.manual_seed(42);np.random.seed(42);random.seed(42)
        if not torch.cuda.is_available():raise RuntimeError('CUDA required for this training run')
        device=torch.device('cuda');torch.backends.cudnn.benchmark=True
        config=dict(vars(args));config={k:str(v) if isinstance(v,Path) else v for k,v in config.items()}
        config.update(seed=42,reference='https://arxiv.org/abs/1604.07316',architecture='PilotNet CNN -> 100 visual features, 13 navigation values -> 64 -> 32, concatenation -> 100 -> 50 -> 10 -> 2 tanh actuators',
          deviations_from_paper=['Learned steering and signed pedal; throttle=max(pedal,0), brake=max(-pedal,0)','Single reconstructed center camera, no recovery-view augmentation','Fixed full-frame resize and specified YUV normalization; ReLU activations','AdamW optimizer and training-only curve/brake balancing'],
          limitations=['One forward image; no temporal video input or simulator perception answers','Routes 08/09 share Town02 roads; route IDs are disjoint, towns/road segments are not guaranteed disjoint','Synthetic reconstructed pixels, not original camera observations'])
        dump(out/'config.json',config)
        snapshot=out/'code';snapshot.mkdir()
        for file in ('pilotnet.py','fusion_pilotnet.py','train_fusion_pilotnet.py'):shutil.copy2(Path(__file__).with_name(file),snapshot/file)
        cache,targets,tr,va,records,audit,nav=prepare(args.data,out,status,args.reuse_cache)
        # Training-only balancing: prevent straight/idle frames dominating without touching validation distribution.
        bins=np.digitize(np.abs(targets[tr,0]),[.02,.1,.3])
        counts=np.bincount(bins,minlength=4)
        weights=np.array([min(5.,len(tr)/max(1,counts[b])/4) for b in bins])
        weights*=np.where(targets[tr,2]>.02,3.,1.)
        weights*=np.where(targets[tr,1]>.1,1.5,1.)
        weights=np.clip(weights,.25,8.)
        sampler=WeightedRandomSampler(torch.as_tensor(weights,dtype=torch.double),len(tr),replacement=True,generator=torch.Generator().manual_seed(42))
        loader=DataLoader(CameraData(cache,tr,targets,nav),batch_size=args.batch_size,sampler=sampler,num_workers=0,pin_memory=True)
        validation=DataLoader(CameraData(cache,va,targets,nav),batch_size=args.batch_size,num_workers=0,pin_memory=True)
        model=PilotNet().to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-5)
        scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,patience=3,factor=.5)
        train_mean=targets[tr].mean(0);baseline=metrics(np.tile(train_mean,(len(va),1)),targets[va])
        dump(out/'baseline.json',dict(training_mean= train_mean.tolist(),validation=baseline))
        dump(out/'sampling.json',dict(steering_bin_edges=[.02,.1,.3],training_bin_counts=counts.tolist(),weight_min=float(weights.min()),weight_max=float(weights.max()),validation_resampled=False))
        best=float('inf');best_epoch=0;history=[]
        status('training',epoch=0,max_epochs=args.epochs,**{k:audit[k] for k in ('training_images','validation_images')},parameters=sum(p.numel() for p in model.parameters()),gpu=torch.cuda.get_device_name(0))
        for epoch in range(1,args.epochs+1):
            epoch_start=time.monotonic();model.train();loss_sum=0.;count=0
            for x,y,_ in loader:
                x=tuple(t.to(device,non_blocking=True) for t in x);y=y.to(device,non_blocking=True)
                optimizer.zero_grad(set_to_none=True);prediction=model(x);loss=((prediction-y)**2).mean()+.5*((prediction[:,1]-prediction[:,2]-(y[:,1]-y[:,2]))**2).mean()
                if not torch.isfinite(loss):raise RuntimeError('Non-finite training loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
                loss_sum+=loss.item()*len(y);count+=len(y)
            pred,true,idx=evaluate(model,validation,device);scores=metrics(pred,true);score=scores['overall_mse'];scheduler.step(score)
            record=dict(epoch=epoch,weighted_sample_training_mse=loss_sum/count,validation=scores,epoch_seconds=time.monotonic()-epoch_start,lr=optimizer.param_groups[0]['lr'])
            history.append(record);dump(out/'history.json',history)
            checkpoint=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),epoch=epoch,config=config,data_audit=audit,validation=scores)
            temp=out/'last.tmp';torch.save(checkpoint,temp);temp.replace(out/'last.pt')
            if score<best:
                best=score;best_epoch=epoch;torch.save(checkpoint,out/'best.pt');np.savez(out/'validation-predictions.npz',predictions=pred,targets=true,sample_indices=idx)
            status('training',**record,best_epoch=best_epoch,best_validation_mse=best,epochs_remaining_estimate=args.epochs-epoch,
                   remaining_minutes_upper_estimate=(args.epochs-epoch)*record['epoch_seconds']/60)
            if epoch-best_epoch>=args.patience:break
        best_model=torch.load(out/'best.pt',map_location=device,weights_only=False);model.load_state_dict(best_model['model'])
        pred,true,idx=evaluate(model,validation,device)
        by_route={route:metrics(pred[[records[int(i)]['route']==route for i in idx]],true[[records[int(i)]['route']==route for i in idx]]) for route in ('route-08','route-09')}
        report=dict(best_epoch=best_epoch,epochs_completed=len(history),validation=metrics(pred,true),per_route=by_route,constant_training_mean_baseline=baseline,
                    parameters=sum(p.numel() for p in model.parameters()),gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    closed_loop_evaluation='not performed; these are held-out offline prediction errors',training_routes=audit['training_routes'],validation_routes=audit['validation_routes'],
                    total_seconds=time.monotonic()-start)
        dump(out/'report.json',report);status('complete',**report)
    except BaseException as exc:status('failed',error=str(exc));raise


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=Path('learning/artifacts/activities/rerendered-camera'))
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--reuse-cache',type=Path,help='Reuse a completed cache after source/order checks; labels are rebuilt')
    parser.add_argument('--epochs',type=int,default=60);parser.add_argument('--patience',type=int,default=12)
    parser.add_argument('--batch-size',type=int,default=256);parser.add_argument('--lr',type=float,default=1e-4)
    args=parser.parse_args();train(args)


if __name__=='__main__':main()
