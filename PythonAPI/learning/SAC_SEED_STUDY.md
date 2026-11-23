# State-only SAC seed comparison

Three runs per condition:

- Scratch seeds 1, 2, 3: random actor, fresh critics, empty replay, no human demonstrations and no critic warmup.
- BC to SAC seed 1: existing verified run `bc-sac-20261122-155742`; new seeds 2 and 3 reuse its exact BC actor, fitted observation normalization, all-64-episode replay (119,606 forward-compatible rows), and 2,000 critic-only warmup updates. These are repeated SAC seeds conditional on the same BC checkpoint, not three independently trained BC models.

There are five new jobs. All receive exactly 200,000 online steps, the original 29 -> 256 -> 256 -> 2 ELU/tanh SAC architecture, previous-control masking, SAC settings and reward implementation. Scratch retains the original `learning_starts=0`; no random-action warm-up period is introduced. The normalization learned during BC is part of the dataset-enabled condition; scratch uses the original identity normalization defaults.

The original executable sources `bc_sac.py`, `environment.py`, `state_env.py`, `signal_features.py`, `signal_timing.py` and `core.py` were checked as byte-for-byte identical to the source snapshot of the original run. The supplied Eq.6.1/Table6.3 labels could not be located as local text; no claim of independent verification against those numbered document sections is made.

Training samples only the same 24 scenarios on routes 00–07. Every run is evaluated at 50k, 100k and 200k on the six routes08–09 scenarios, then on the final six routes10–11 scenarios. All reward and strict-parking termination behavior remain unchanged. Both strict-parking results and retrospective destination-stop results are reported using the same scoring functions for all seeds; the primary destination criterion follows the user's earlier waiver of precise parking.

Routes08–09 are **seen in demonstration replay for the BC-enabled condition**, exactly as in the original run. They are not an unseen-route comparison for that condition. Routes10–11 are absent from online training and offline replay for both conditions. They share the same town and some road geometry, so unseen-town/general-road claims are not justified.

The comparison estimates the value of the complete human-data pipeline (BC weights, learned normalization, replay and critic warmup) versus online SAC alone. It does not isolate BC initialization from replay, and it does not guarantee that human data helps before the results exist.

Run with the project interpreter from PythonAPI:

```powershell
..\.venv\Scripts\python.exe -u -m learning.sac_seed_study --out learning/artifacts/activities/sac-seed-study-new
```

The latest batch directory is identified by `artifacts/activities/latest-sac-seed-study.txt`. Its `status.json` identifies the active condition/seed. The active child directory has `status.json`, `initialization.json`, `sac-settings.json`, paired checkpoint files and per-scenario evaluation telemetry. Logs are in the batch root. Run the same batch command with its existing output directory to resume completed/checkpointed work; it does not start duplicate completed runs. Interrupt/resume retains step and replay consistency but does not promise bit-identical stochastic trajectories across process restarts.

After all five jobs finish, `comparison.json` and `RESULTS.md` are generated automatically. For completion, success rate and collisions/km, they contain per-seed values plus the unweighted mean, minimum and maximum over the three seeds at every checkpoint and at final held-out evaluation. Min–max is descriptive seed variation, not a confidence interval. Undefined collision rates from zero-distance runs are marked with the number of defined seeds, rather than invented values. The collision-count convention is the original one: collision episodes per total driven km.

Do not launch another recorder, driving demo, rendering job or CARLA clock owner while this batch is active.
