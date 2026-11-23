"""Episode metrics and paired, scenario-level uncertainty estimates."""
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .core import DT, dump


def mean(values):
    return float(np.mean(values)) if len(values) else None


def percentile(values, q):
    return float(np.percentile(values, q)) if len(values) else None


def summarize_episode(rows, scenario, model, latencies=()):
    if not rows:
        raise ValueError('Cannot summarize an empty episode')
    speed = np.asarray([r['speed_mps'] for r in rows])
    # Centered five-sample moving average, edge padded, then two time derivatives.
    smoothed = np.convolve(np.pad(speed, (2, 2), mode='edge'), np.ones(5) / 5, mode='valid')
    jerk = np.gradient(np.gradient(smoothed, DT), DT) if len(speed) >= 3 else np.zeros_like(speed)
    lateral = [r['lateral_m'] for r in rows if not r['junction']]
    junction = [r['lateral_m'] for r in rows if r['junction']]
    steer = [r['steer'] for r in rows]
    return dict(scenario_id=scenario['id'], scenario_kind=scenario['kind'], seed=scenario['seed'], model=model,
                outcome=rows[-1]['outcome'], success=int(rows[-1]['outcome'] == 'success'),
                completion=rows[-1]['completion'], elapsed_s=rows[-1]['elapsed_s'], decisions=len(rows),
                collisions=int(any(r['collision'] for r in rows)),
                red_violations=sum(int(r['red_violation']) for r in rows),
                signal_encounters=rows[-1]['signal_encounters'], distance_km=sum(r['distance_m'] for r in rows) / 1000,
                lateral_mean_m=mean(lateral), lateral_p95_m=percentile(lateral, 95),
                junction_lateral_mean_m=mean(junction), junction_lateral_p95_m=percentile(junction, 95),
                speeding_fraction=mean([r['speed_mps'] > r['speed_cap_mps'] + 1 / 3.6 for r in rows]),
                jerk_rms_mps3=float(np.sqrt(np.mean(jerk ** 2))),
                steering_rate_mean=mean(np.abs(np.diff(steer)) / DT) if len(steer) > 1 else 0.0,
                latency_median_ms=percentile(latencies, 50), latency_p95_ms=percentile(latencies, 95))


def wilson(successes, count):
    if not count:
        return [None, None]
    z, p = 1.96, successes / count
    denominator = 1 + z * z / count
    midpoint = (p + z * z / (2 * count)) / denominator
    half = z * np.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / denominator
    return [float(midpoint - half), float(midpoint + half)]


def aggregate(episodes):
    if not episodes:
        raise ValueError('No valid episodes')
    successes = sum(e['success'] for e in episodes)
    distance = sum(e['distance_km'] for e in episodes)
    encounters = sum(e['signal_encounters'] for e in episodes)
    result = dict(episodes=len(episodes), success_rate=successes / len(episodes),
                  success_rate_ci95=wilson(successes, len(episodes)),
                  mean_completion=mean([e['completion'] for e in episodes]),
                  collision_episode_rate=mean([e['collisions'] > 0 for e in episodes]),
                  collisions_per_km=sum(e['collisions'] for e in episodes) / distance if distance else None,
                  red_violations_per_encounter=sum(e['red_violations'] for e in episodes) / encounters if encounters else None,
                  successful_travel_time_median_s=percentile([e['elapsed_s'] for e in episodes if e['success']], 50),
                  outcomes=dict(Counter(e['outcome'] for e in episodes)))
    for key in ('lateral_mean_m', 'lateral_p95_m', 'junction_lateral_mean_m', 'junction_lateral_p95_m',
                'speeding_fraction', 'jerk_rms_mps3', 'steering_rate_mean', 'latency_median_ms', 'latency_p95_ms'):
        result[key + '_episode_mean'] = mean([e[key] for e in episodes if e.get(key) is not None])
    return result


def rank(episodes):
    return (mean([e['success'] for e in episodes]), mean([e['completion'] for e in episodes]),
            -sum(e['collisions'] + e['red_violations'] + int(e['outcome'] == 'offroad') for e in episodes))


def write_results(directory, episodes):
    directory = Path(directory)
    dump(directory / 'episodes.json', episodes)
    dump(directory / 'summary.json', aggregate(episodes))
    with (directory / 'episodes.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(episodes[0]))
        writer.writeheader()
        writer.writerows(episodes)


def compare(baseline_path, candidate_paths, output):
    baseline_run = json.loads((Path(baseline_path).parent / 'run.json').read_text())
    if not baseline_run.get('complete'):
        raise ValueError('Baseline evaluation is incomplete')
    baseline = json.loads(Path(baseline_path).read_text())
    base = {e['scenario_id']: e for e in baseline}
    if len(base) != len(baseline):
        raise ValueError('Duplicate scenarios in baseline')
    rng = np.random.default_rng(42)
    comparisons = []
    for path in candidate_paths:
        candidate_run = json.loads((Path(path).parent / 'run.json').read_text())
        if not candidate_run.get('complete') or candidate_run['manifest_sha256'] != baseline_run['manifest_sha256']:
            raise ValueError('Evaluation incomplete or benchmark manifests differ')
        candidate = json.loads(Path(path).read_text())
        other = {e['scenario_id']: e for e in candidate}
        if len(other) != len(candidate) or set(base) != set(other):
            raise ValueError('Comparisons require exactly matching, unique scenario sets')
        keys = sorted(base)
        if any(base[k]['seed'] != other[k]['seed'] for k in keys):
            raise ValueError('Scenario seed mismatch')
        difference = np.array([other[k]['success'] - base[k]['success'] for k in keys])
        boot = rng.choice(difference, size=(10000, len(difference)), replace=True).mean(axis=1)
        comparisons.append(dict(candidate=str(path), summary=aggregate(candidate),
                                success_delta=float(difference.mean()),
                                paired_bootstrap_ci95=np.percentile(boot, [2.5, 97.5]).tolist(),
                                completion_delta=mean([other[k]['completion'] - base[k]['completion'] for k in keys])))
    result = dict(baseline=aggregate(baseline), comparisons=comparisons,
                  seed_success_delta_mean=mean([c['success_delta'] for c in comparisons]),
                  seed_success_delta_std=float(np.std([c['success_delta'] for c in comparisons])))
    output = Path(output)
    dump(output / 'comparison.json', result)
    lines = ['# IL versus PPO', '', 'Results apply only to the frozen benchmark and evaluated scenarios.', '',
             '| Model | Success | Completion | Collision episodes |', '|---|---:|---:|---:|']
    for label, stats in [('IL', result['baseline'])] + [(Path(c['candidate']).parent.name, c['summary']) for c in comparisons]:
        lines.append(f"| {label} | {stats['success_rate']:.1%} | {stats['mean_completion']:.1%} | {stats['collision_episode_rate']:.1%} |")
    lines += ['', 'Paired success-rate differences (candidate − IL):']
    for c in comparisons:
        low, high = c['paired_bootstrap_ci95']
        claim = 'improvement supported' if low > 0 else ('regression supported' if high < 0 else 'inconclusive/tie')
        lines.append(f"- {Path(c['candidate']).parent.name}: {c['success_delta']:+.1%}, 95% interval [{low:+.1%}, {high:+.1%}]; {claim}.")
    (output / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return result
