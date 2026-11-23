"""Shared evaluation runner; infrastructure failures are separately logged."""
from pathlib import Path
import json
import time

import numpy as np

from .core import dump
from .environment import InvalidAttempt
from .metrics import summarize_episode, write_results


def evaluate(env, model, scenarios, output, model_id, videos=False, max_retries=2):
    output = Path(output)
    if (output / 'run.json').exists() or (output / 'episodes.json').exists():
        raise FileExistsError('Evaluation output exists; choose a new directory to preserve prior results')
    output.mkdir(parents=True, exist_ok=True)
    dump(output / 'run.json', dict(model=model_id, manifest_sha256=env.manifest['sha256'], complete=False))
    episodes, invalid = [], []
    started = time.perf_counter()
    for scenario in scenarios:
        for attempt in range(max_retries + 1):
            rows, latencies = [], []
            writer = None
            try:
                obs, _ = env.reset(options={'scenario': scenario})
                if videos:
                    import imageio.v2 as imageio
                    writer = imageio.get_writer(str(output / f"{scenario['id']}-attempt{attempt}.mp4"), fps=10,
                                                macro_block_size=1)
                while True:
                    begin = time.perf_counter()
                    action, _ = model.predict(obs, deterministic=True)
                    latencies.append((time.perf_counter() - begin) * 1000)
                    obs, _, terminated, truncated, info = env.step(action)
                    rows.append(info)
                    if writer:
                        writer.append_data(env.render())
                    if terminated or truncated:
                        break
                episode = summarize_episode(rows, scenario, model_id, latencies)
                episodes.append(episode)
                dump(output / f"{scenario['id']}-telemetry.json", rows)
                write_results(output, episodes)
                print(f"{model_id}: {scenario['id']} {episode['outcome']} completion={episode['completion']:.1%}", flush=True)
                break
            except InvalidAttempt as exc:
                invalid.append(dict(scenario_id=scenario['id'], attempt=attempt, error=str(exc)))
                dump(output / 'invalid_attempts.json', invalid)
                if attempt == max_retries:
                    raise InvalidAttempt(f"Repeated infrastructure failure in {scenario['id']}; evaluation incomplete") from exc
            finally:
                if writer:
                    writer.close()
    duration = time.perf_counter() - started
    dump(output / 'run.json', dict(model=model_id, manifest_sha256=env.manifest['sha256'],
                                  scenario_ids=[s['id'] for s in scenarios], wall_seconds=duration,
                                  decisions_per_wall_second=sum(e['decisions'] for e in episodes) / max(duration, 1e-9),
                                  invalid_attempts=len(invalid), complete=True))
    return episodes
