"""Validate completed closed-loop trials and write a concise comparison report."""
import json
from pathlib import Path
import numpy as np
from .core import dump


def main():
    base=Path('learning/artifacts/activities');name=(base/'latest-fusion-pilotnet-eval.txt').read_text().strip();root=base/name
    assert json.loads((root/'status.json').read_text())['phase']=='complete'
    comparison=json.loads((root/'comparison.json').read_text());ids=set(comparison['scenario_ids']);assert len(ids)==6
    reference={e['scenario_id']:e['seed'] for e in comparison['pilotnet']['episodes']}
    for method in ('image_only_pilotnet','state_bc','state_sac_200k'):
        assert {e['scenario_id']:e['seed'] for e in comparison[method]['episodes']}==reference
    diagnostics=[]
    for scenario in sorted(ids):
        rows=json.loads((root/'pilotnet'/f'{scenario}-telemetry.json').read_text())
        assert all(b['frame']-a['frame']==2 for a,b in zip(rows,rows[1:]))
        assert all(r['throttle']*r['brake']==0 for r in rows), 'Conflicting pedal outputs'
        assert all(-1<=r['steer']<=1 and 0<=r['throttle']<=1 and 0<=r['brake']<=1 for r in rows)
        assert all(np.isfinite([r['steer'],r['throttle'],r['brake'],r['speed_mps']]).all() for r in rows)
        diagnostics.append(dict(scenario=scenario,decisions=len(rows),outcome=rows[-1]['outcome'],completion=rows[-1]['completion'],
          mean_throttle=float(np.mean([r['throttle'] for r in rows])),mean_brake=float(np.mean([r['brake'] for r in rows])),
          simultaneous_pedals_fraction=float(np.mean([r['throttle']>.05 and r['brake']>.05 for r in rows])),
          max_speed_kmh=max(r['speed_mps'] for r in rows)*3.6,blocked_fraction=float(np.mean([r['blocked'] for r in rows]))))
    dump(root/'verification.json',dict(passed=True,paired_scenarios_and_seeds=True,exact_two_frame_actions=True,finite_bounded_actuators=True,episodes=len(ids)))
    dump(root/'pedal-diagnostics.json',diagnostics)
    text=['# Camera + speed/navigation PilotNet: closed-loop comparison','',
          'Fresh evaluation of PilotNet visual features fused with speed and navigation instructions on routes 08 and 09, three signal offsets each. Goal: reach destination and stop; precise parking is optional. No retraining or driving controller was added. The learned signed pedal is decoded to exclusive throttle or brake, with no speed/path/signal controller.','']
    for key,label in [('pilotnet','Camera + speed/navigation PilotNet BC'),('image_only_pilotnet','Earlier image-only PilotNet BC'),('state_bc','Earlier state-based BC'),('state_sac_200k','Earlier state-based SAC 200k')]:
        group=comparison[key];s=group['summary'];es=group['episodes']
        text.extend([f'## {label}','',f"- Success: {sum(e['success'] for e in es)}/{len(es)}; mean route completion: {s['mean_completion']*100:.2f}%.",
          f"- Outcomes: {s['outcomes']}. Collision episodes: {sum(e['collisions']>0 for e in es)}; red-light violations: {sum(e['red_violations'] for e in es)}.",
          f"- Mean speeding fraction: {s['speeding_fraction_episode_mean']*100:.2f}%; mean lateral error: {s['lateral_mean_m_episode_mean']:.3f} m.",
          f"- Method: {group['method']}.",''])
    text.extend(['## Failure diagnostics',''])
    for d in diagnostics:
        text.append(f"- {d['scenario']}: {d['outcome']}, {d['completion']*100:.2f}% completion; average throttle {d['mean_throttle']*100:.1f}%, brake {d['mean_brake']*100:.1f}%; both pedals above 5% on {d['simultaneous_pedals_fraction']*100:.1f}% of frames; max speed {d['max_speed_kmh']:.3f} km/h.")
    text.extend(['','## Interpretation','',
      'Zero violations while stationary do not establish driving safety. Offline validation loss improvement did not establish successful closed-loop driving. The new model explicitly receives speed and navigation instructions, and its output encoding prevents simultaneous pedals. Persistent braking, missed signal responses and perception/distribution limits must be assessed from the saved episodes; improved loss alone does not establish driving success. These are supported failure mechanisms to address, not evidence that the NVIDIA convolutional architecture itself cannot work.','',
      'The stuck counter excludes blocked/red-light waiting. Repeated red phases can reset the counter before thirty consecutive unblocked stationary seconds accrue, so a stationary case can finish as timeout. The evaluation retained these existing rules.','',
      'Comparison caveats:',''])
    text.extend('- '+note for note in comparison['comparison_notes'])
    text.extend(['','The six cases comprise two routes with three offsets, not six independent road networks. Validation routes were used for PilotNet checkpoint selection, so they are not an untouched final test. Full telemetry, paired metrics and verification checks are preserved in this directory.'])
    (root/'RESULTS.md').write_text('\n'.join(text)+'\n')
    print(root/'RESULTS.md')


if __name__=='__main__':main()
