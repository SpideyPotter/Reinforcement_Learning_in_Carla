"""Explicit pre-action transition storage and reviewed episode datasets."""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .core import COMMANDS, action_from_pedals, dump, read_manifest


class Recorder:
    def __init__(self, directory, manifest_hash, scenario, initial_obs):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        (self.directory / 'frames').mkdir()
        self.meta = dict(schema_version=1, manifest_sha256=manifest_hash, scenario=scenario,
                         reviewed=False, outcome='incomplete', simultaneous_pedal_samples=0)
        self.stream = (self.directory / 'transitions.jsonl').open('w', encoding='utf-8')
        self.index = 0
        self.save_frame(0, initial_obs['image'][-3:])
        self.obs = initial_obs
        dump(self.directory / 'meta.json', self.meta)

    def save_frame(self, index, frame):
        Image.fromarray(frame.transpose(1, 2, 0)).save(self.directory / 'frames' / f'{index:06d}.png')

    def append(self, action, next_obs, info, flagged=False, simultaneous=False):
        self.save_frame(self.index + 1, next_obs['image'][-3:])
        record = dict(index=self.index, previous=max(0, self.index - 1), current=self.index,
                      next=self.index + 1, state=self.obs['state'].tolist(), action=np.asarray(action).tolist(),
                      next_state=next_obs['state'].tolist(), flagged=bool(flagged), info=info)
        self.stream.write(json.dumps(record) + '\n')
        self.stream.flush()
        self.index += 1
        self.meta['simultaneous_pedal_samples'] += int(simultaneous)
        self.obs = next_obs

    def close(self, outcome):
        self.stream.close()
        self.meta.update(outcome=outcome, transitions=self.index)
        dump(self.directory / 'meta.json', self.meta)


def review(directory, accepted):
    path = Path(directory) / 'meta.json'
    meta = json.loads(path.read_text())
    if accepted and meta['outcome'] != 'success':
        raise ValueError('Only successful episodes may enter the demonstration dataset')
    meta['reviewed'] = bool(accepted)
    dump(path, meta)


def build_index(root, manifest_path, output):
    manifest = read_manifest(manifest_path)
    known = {s['id']: s for s in manifest['scenarios']}
    records, episodes, seen_scenarios = [], [], set()
    for path in sorted(Path(root).glob('*/meta.json')):
        meta = json.loads(path.read_text())
        if not meta.get('reviewed') or meta['outcome'] != 'success':
            continue
        if meta['manifest_sha256'] != manifest['sha256']:
            raise ValueError(f'Wrong manifest in {path}')
        scenario = meta['scenario']
        if scenario != known.get(scenario['id']):
            raise ValueError('Scenario differs from frozen manifest')
        split = scenario['split']
        if split == 'recovery':
            split = 'train'
        if split not in ('train', 'val', 'test'):
            raise ValueError('Online validation/final evaluation scenarios cannot enter the dataset')
        if scenario['id'] in seen_scenarios:
            raise ValueError('Multiple accepted attempts for one scenario; reject duplicates explicitly')
        seen_scenarios.add(scenario['id'])
        transitions = [json.loads(line) for line in (path.parent / 'transitions.jsonl').read_text().splitlines()]
        bad = {r['index'] for r in transitions if r['flagged'] or r['info'].get('collision')}
        for r in transitions:
            # Exclude both frames in a contaminated stack and the terminal collision action.
            if r['index'] in bad or r['index'] - 1 in bad:
                continue
            files = [path.parent / 'frames' / f'{r[k]:06d}.png' for k in ('previous', 'current', 'next')]
            if not all(f.is_file() for f in files):
                raise ValueError(f'Missing transition image in {path.parent}')
            action = r['action']
            category = 'brake' if action[1] < -.05 else ('turn' if abs(action[0]) > .1 else 'ordinary')
            records.append(dict(episode=path.parent.name, split=split, previous=str(files[0].resolve()),
                                current=str(files[1].resolve()), next=str(files[2].resolve()),
                                state=r['state'], action=action, category=category))
        episodes.append(dict(episode=path.parent.name, split=split, scenario_id=scenario['id']))
    result = dict(schema_version=1, manifest_sha256=manifest['sha256'], episodes=episodes, samples=records)
    for split in ('train', 'val', 'test'):
        if not any(r['split'] == split for r in records):
            raise ValueError(f'No reviewed samples in {split}')
    dump(output, result)
    return result


def legacy_pairs(csv_path):
    """Conservative import audit: return usable frame-t/control-(t+1) pairs.

    Legacy episodes have no frozen scenario identity, so are NOT silently admitted
    into the primary benchmark. This export supports exploratory pretraining only.
    """
    with Path(csv_path).open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    def valid(r):
        return (r.get('pedal_valid') == '1' and r.get('driver_flag', '0') == '0'
                and r.get('reverse', '0') == '0' and r.get('hand_brake', '0') == '0'
                and float(r.get('collision_count') or 0) == 0 and r.get('front_image'))
    result = []
    for a, b in zip(rows, rows[1:]):
        if (valid(a) and valid(b) and a['episode_id'] == b['episode_id']
                and int(b['frame']) == int(a['frame']) + 1):
            image = Path(csv_path).parent / a['front_image']
            next_image = Path(csv_path).parent / b['front_image']
            if image.is_file() and next_image.is_file():
                result.append(dict(image=str(image.resolve()), next_image=str(next_image.resolve()),
                                   episode=a['episode_id'], frame=int(a['frame']),
                                   action=action_from_pedals(float(b['steer']), float(b['throttle']), float(b['brake'])).tolist()))
    return result
