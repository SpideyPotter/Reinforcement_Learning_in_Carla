# BC to SAC: direct learned steering and longitudinal control

Completed run: [results and goal definitions](C:/Games/Carla/PythonAPI/learning/artifacts/activities/bc-sac-20261122-155742/RESULTS.md). SAC completed200k online steps. The user subsequently waived exact parking; destination-only rescoring gives6/6 arrivals on08/09 and6/6 on update-excluded10/11, with one fresh live confirmation. Original strict-parking scores remain0/6 and are preserved. Speeding remains an issue.

This experiment uses a 29-field state observation, a 256/256 ELU MLP and two tanh-bounded actions: steering and signed longitudinal control. Positive longitudinal control becomes throttle; negative becomes brake. Gear stays forward. There is no geometric controller, PID, signal action guard or parking controller.

Previous steering and pedal fields are masked to zero before normalization. The 29-field external schema and 0.1-second decision timing remain unchanged. Signal observations are reconstructed with the same forward-facing-light selection in replay and live driving. Recorded and live rewards both use the corrected total speeding penalty coefficient of 2.

## Data and splits

- All 64 source episodes are audited against the same recording manifest.
- Only accepted successful human drives supply BC targets: routes00–07 train; routes08–09 provide BC validation and closed-loop checkpoint selection.
- Stationary/coasting BC samples are thinned while preserving windows around braking, starts and signal changes. Turning, braking, restarting, nearby lights and lead frames receive loss weights.
- SAC replay includes all 64 episodes, including collisions, offroad, red-light, stuck and aborted attempts. It uses 119,606 compatible forward transitions out of 120,575 source rows. The 969 reverse/gear-switch rows cannot represent forward-only two-action dynamics and are excluded. Every episode still contributes.
- Crucially, all64 replay includes attempts on routes08/09. Their SAC checks are **seen-route evaluations**, not evidence of unseen-route generalization. Routes10/11 remain excluded from all BC/replay/online learning updates and are used for final comparison. They share town roads with training and have appeared in earlier experiments.
- True terminal failures do not bootstrap. Time limits and manual interruption endings are treated as truncations and may bootstrap. Episodes are not stitched together across gaps.

The current audited BC sets contain 56,609 training and 12,420 validation samples after forward filtering and idle thinning.

## Training

BC trains the SAC actor's deterministic tanh mean, tracking steering and longitudinal losses separately. Candidate checkpoints are evaluated driving full routes08/09 and selected by success, completion and violations.

SAC receives the selected BC actor and fixed input normalization, with fresh twin Q critics and optimizer state. Replay is prefilled from the 64 attempts. A 2,000-update critic-only warmup calibrates Q before online actor updates; an assertion checks that the actor is unchanged during this warmup.

The SAC run then collects **200,000 new online steps**, separately from replay-prefill transitions. It uses the 24 full training scenarios on routes00–07 for online rollouts. It evaluates routes08/09 at 50k, 100k and 200k, then compares BC and SAC on routes10/11. It is standard SAC after the critic warmup, not PPO or a reference-anchored policy.

Hyperparameters: CPU, two Torch threads, learning rate 1e-4, batch256, buffer500k, one gradient update per four environment steps, gamma0.995, tau0.005, automatic entropy initialized at0.01 with target entropy-3. Initial exploration standard deviations are0.03 steering and0.08 longitudinal control.

Models and replay are saved in pairs every10k steps, with fixed50k/100k/200k pairs and resumable metadata. Each run archives the source code, derived manifest, input audit, BC losses, episode telemetry, metrics and report. The report is the authority on actual completed work; planned checks are not results.

Run from `C:\Games\Carla\PythonAPI`:

The engine-starting PowerShell entry point is `C:\Games\Carla\PythonAPI\learning\start_bc_sac.ps1`. It refuses to launch a second known simulator owner. The current agent-launched run is detached with stdout/stderr in `artifacts/activities/job-logs`, so further chat messages do not terminate its process.

```powershell
..\.venv\Scripts\python.exe -u -m learning.bc_sac_workflow --out learning/artifacts/activities/bc-sac-NEW-RUN
```

Resume a saved paired checkpoint:

```powershell
..\.venv\Scripts\python.exe -u -m learning.bc_sac_workflow --out learning/artifacts/activities/bc-sac-EXISTING-RUN --resume
```

CARLA must be running on port2000. Keep rendering, recording and other synchronous clients stopped while this workflow owns the simulator clock. The camera re-render job is not launched by this workflow.
