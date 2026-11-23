# First 23-drive imitation/RL pilot

Run from `C:\Games\Carla\PythonAPI`:

```powershell
..\.venv\Scripts\python.exe -u -m learning.pilot_workflow
```

The pilot reads kept human demonstrations from the current longer-track dataset
and three earlier demonstrations (two road drives and one short parking drive).
Source recordings and manifests remain unchanged. Earlier demonstrations enter
training only, with explicit feature/action conversion and provenance.

All three current route-05 drives are withheld as an offline validation set.
The designated validation routes (08 and 09) select BC checkpoints online; they
do not supply training gradients. Evaluation routes 10 and 11 remain untouched
until final matched BC/PPO evaluation. Starts and roads overlap, as documented
in the benchmark, so the pilot does not establish unseen-road generalization.

The script performs up to 20 BC epochs (eight-epoch offline patience), a PPO
warm start with a fresh critic, 4,096 PPO decisions, and matched evaluation of
the BC validation-selected checkpoint and the fixed 4,096-step PPO endpoint.
PPO best.zip may still be its initial checkpoint because the normal validation
interval is 10,000 decisions; this pilot evaluates last.zip to measure the
actual 4,096-step endpoint without selecting on held-out results.

Each run creates a new `learning/artifacts/activities/pilot-20261122-TIME` folder.
`dataset-provenance.json` records every accepted source, conversion, and split.
`status.json` records the current phase. BC/PPO checkpoints, per-episode telemetry,
metrics and `pilot-report.json` are preserved. The current dataset is 23 kept
drives total, 54,038 training transitions and 8,535 offline-validation transitions.
The pipeline runs CARLA headless with FFB unused. It is a short execution pilot;
completion does not by itself mean the learned policy can drive successfully.

## Rerun without previous-control inputs

```powershell
..\.venv\Scripts\python.exe -u -m learning.pilot_workflow --no-previous-controls
```

This variant physically removes `previous_steer` and `previous_longitudinal` in
the network feature extractor, from both actor and critic. Raw recordings and
environment observation vectors stay unchanged. The extra gear/signed-speed
fields are retained. Tests verify zero gradients for the removed features and
identical single-observation predictions when only those values change, also
after serialization and PPO updates. Warm-start PPO uses the same extractor,
copies the BC actor, and keeps a fresh critic.

The run checks that the same 23 recordings and the same train/validation counts
are used, and writes to a separate `pilot-no-history-20261122-TIME` folder.
Its report compares both policies to the original pilot on the same six scenarios.
This is a repeated small benchmark, not a new independent test set or proof of
statistically reliable improvement. The original baseline models are preserved.

New state BC and scratch-PPO models omit previous-control inputs by default.
`--no-previous-controls` remains an explicit spelling for the pilot. Reproducing
the original history-input baseline requires `--legacy-previous-controls`.
Warm-start/resume retain their checkpoint-compatible architecture.
