# Human imitation followed by direct-actuator PPO

This is the requested learned driver. Its network directly outputs steering, throttle and brake. There is no geometric steering, PID speed tracking, light-braking guard or parking controller. The simulator applies the network's outputs, clipped to legal actuator ranges, in forward gear. Simulator route geometry and traffic-light information are state inputs; this is not camera perception. The camera, map and boundaries are viewing aids.

The 30 accepted current-task human drives are preserved. Routes 00–07 (24 drives) provide supervised updates. Routes 08–09 (6 drives) provide offline validation and simulator checkpoint selection, never learning updates. Routes 10–11 are final evaluation, with shared town roads and parking lot. Older experiments have used those evaluation routes, so this is not a fresh unseen-road benchmark. Three earlier supplemental drives are not included in this current-task run.

Human reverse samples and stationary unblocked hesitation samples are excluded from the derived forward-only training tensors. Turning and restart examples receive additional loss weight. Mirroring flips ego-relative lateral geometry and human steering, keeping the human pedal targets. Saved source recordings are not rewritten. Input normalization uses training samples only. Previous steering and pedal inputs have no computational path to the actor. The steering branch sees route geometry and speed; signal flags cannot become steering shortcuts. Pedal branches learn release/press probabilities and continuous pedal amounts, including exact zero via the learned gates.

Signal sensing is direction-aware. Derived training inputs recompute signal features from the recorded vehicle poses, the frozen traffic-light schedule and the map's light groups; live sensing uses the same direction check. About 3.5% of the original recordings' signal-state entries differ under this check. Source observations remain preserved. The fixed `signal-layout-town02.json` records the audited map hash, traffic-light groups and vehicle front extent. The direct experiment's speeding reward coefficient is 2 rather than .2: the old coefficient was smaller than the reward from extra route progress and therefore still incentivized speeding. No control is overridden by either correction.

The actor is first trained by behavioral cloning. Checkpoints are selected using validation-route driving, not just average action error. PPO then receives the BC actor and input normalization, with a fresh critic and optimizer. RL samples only training routes. Fixed checkpoints are saved at exactly 50,000, 100,000 and 200,000 steps, with validation-route driving between training segments. Final BC and PPO evaluation uses matching scenarios. These are planned checks, not a claim of successful driving; read each run's status and report for actual results.

The first unregularized 50k PPO diagnostic regressed from BC's 2/6 validation successes and 99.7% completion to 0/6 and 3.0% completion. The corrected run uses `AnchoredPPO`: after each PPO rollout update, training-only BC-reference penalties and human imitation updates discourage forgetting. The steering mean is anchored without fixing its exploration variance; pedal distributions use a weaker reference penalty. All actuator weights can still learn from RL. The reference is excluded from inference checkpoints and never supplies a simulator action. The corrected run restarts from BC for its own full 200k steps; the failed diagnostic is preserved separately.

The direct environment adds turning rate and longitudinal acceleration to the original 29 state fields. These motion fields are available to the RL critic only: the final actor excludes them because the diagnostic actor learned another copying shortcut. Human values are reconstructed from successive telemetry rows; live values come from measured angular velocity and speed changes. The derived manifest records the 31-field schema and each run archives its source code.

RL training samples equally from full training scenarios and suffix scenarios starting around one-third, two-thirds and 35 metres before the goal. Every suffix comes only from routes 00–07. This gives the learner experience of later turns and parking despite early failures. Validation/evaluation retain their original full routes. Report curriculum training success separately from full-route evaluation success.

Run from PowerShell:

```powershell
cd C:\Games\Carla
.\PythonAPI\learning\start_learning_pilot.ps1
```

Each run writes a separate `artifacts/activities/direct-<timestamp>` directory containing its derived manifest, data audit, BC history, simulator telemetry, models, status and comparison report.

To view a direct checkpoint with one camera, map and boundaries, use that run's own manifest:

```powershell
cd C:\Games\Carla\PythonAPI
..\.venv\Scripts\python.exe -m learning.learned_demo --direct --manifest learning/artifacts/activities/direct-<timestamp>/manifest.json --model learning/artifacts/activities/direct-<timestamp>/ppo-200000.zip --fullscreen --pick-route
```

