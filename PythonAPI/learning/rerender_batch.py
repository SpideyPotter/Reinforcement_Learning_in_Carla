"""Resume single-camera reconstruction of accepted drives, verifying every image and label."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import time
from PIL import Image
from .core import dump
from .rerender_drive import rerender, training_eligible


def verify(source, output):
    start = time.monotonic()
    data = json.loads(source.read_text())
    rows = data['transitions']
    meta = json.loads((output/'metadata.json').read_text())
    assert meta['complete'] and not meta.get('limited_smoke_test'), 'Incomplete render'
    assert meta['source_sha256'] == hashlib.sha256(source.read_bytes()).hexdigest(), 'Source checksum changed'
    frames = [json.loads(line) for line in (output/'frames.jsonl').open()]
    labels = [json.loads(line) for line in (output/'transitions.jsonl').open()]
    assert len(frames) == len(rows)+1 and len(labels) == len(rows)
    indexed = {f['state_index']: f for f in frames}
    assert set(indexed) == set(range(len(rows)+1))
    assert len({f['render_frame'] for f in frames}) == len(frames)
    for i in range(len(rows)+1):
        assert indexed[i]['image'] == f'images/{i:06d}.jpg'
        with Image.open(output/indexed[i]['image']) as image:
            image.load()
            assert image.size == (640,360) and image.mode == 'RGB'
    for i, (label, row) in enumerate(zip(labels, rows)):
        assert label['source_transition_index'] == i
        for key in ('action','raw_throttle','raw_brake','observation','next_observation','reward','terminated','truncated'):
            assert label[key] == row[key], (i,key)
        assert label['image'] == indexed[i]['image'] and label['next_image'] == indexed[i+1]['image']
        assert label['render_frame'] == indexed[i]['render_frame'] and label['next_render_frame'] == indexed[i+1]['render_frame']
        assert label['source_frame'] == row['frame'] and label['source_next_frame'] == row['next_frame']
        assert label['training_eligible'] == training_eligible(i,row)
    result = dict(all_images_decoded=True, images=len(frames), labels=len(rows),
                  source_actions_and_observations_unchanged=True, source_sha256_unchanged=True,
                  all_frame_pairs_match=True, all_render_frame_ids_unique=True,
                  eligible_forward_training_pairs=sum(training_eligible(i,r) for i,r in enumerate(rows)),
                  validation_seconds=time.monotonic()-start)
    dump(output/'verification.json', result)
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,default=Path('learning/artifacts/activities/human-sim-parking'))
    parser.add_argument('--out',type=Path,default=Path('learning/artifacts/activities/rerendered-camera'))
    parser.add_argument('--manifest',type=Path,default=Path('learning/artifacts/activities/benchmark-parking.json'))
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    sources=[]
    for path in sorted(args.source.glob('*-transitions.json')):
        record=json.loads(path.read_text())
        if record.get('accepted') and record.get('outcome')=='success':sources.append(path)
    if len(sources)!=30:raise ValueError(f'Expected 30 accepted drives, found {len(sources)}')
    started=time.monotonic();completed=[];total=sum(len(json.loads(p.read_text())['transitions'])+1 for p in sources)
    def status(phase,**extra):
        dump(args.out/'batch-status.json',dict(phase=phase,pid=os.getpid(),total_drives=len(sources),
             completed_drives=len(completed),total_images=total,completed_images=sum(r['images'] for r in completed),
             elapsed_seconds=time.monotonic()-started,updated_at=datetime.now().astimezone().isoformat(),**extra))
    status('starting')
    try:
        for source in sources:
            output=args.out/source.name.removesuffix('-transitions.json')
            status('processing',current_drive=source.name)
            if output.exists():
                meta_path=output/'metadata.json'
                meta=json.loads(meta_path.read_text()) if meta_path.exists() else {}
                if not meta.get('complete') or meta.get('limited_smoke_test'):
                    output.rename(output.with_name(output.name+'-incomplete-'+datetime.now().strftime('%Y%m%d-%H%M%S')))
            if not output.exists():rerender(source,args.manifest,output)
            result=verify(source,output);completed.append(dict(source=str(source.resolve()),output=str(output.resolve()),**result))
            dump(args.out/'batch-results.json',completed)
            status('between_drives');print(f'BATCH: {len(completed)}/{len(sources)} verified; {source.name}',flush=True)
        status('complete');print('BATCH COMPLETE',flush=True)
    except BaseException as exc:
        status('failed',error=str(exc));raise


if __name__=='__main__':main()
