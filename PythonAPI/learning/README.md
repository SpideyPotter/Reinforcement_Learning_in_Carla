# Town02 imitation learning and reinforcement learning

**Camera + speed/navigation imitation:** [FUSION_PILOTNET_WORKFLOW.md](FUSION_PILOTNET_WORKFLOW.md) documents the learned model with a navigation input whitelist and signed-pedal head. Routes 08/09 are validation-only. Latest training and evaluation directories are recorded in `artifacts/activities/latest-fusion-pilotnet.txt` and `latest-fusion-pilotnet-eval.txt`.

**Image imitation learning:** [PILOTNET_WORKFLOW.md](PILOTNET_WORKFLOW.md) documents the NVIDIA DAVE-2/PilotNet backbone trained on reconstructed images and original steering/throttle/brake, with routes 08 and 09 reserved for validation. Run status and checkpoints are under the directory named in `artifacts/activities/latest-pilotnet-run.txt`.

**State-policy experiment:** [BC_SAC_WORKFLOW.md](BC_SAC_WORKFLOW.md) describes successful-drive BC followed by SAC200k with replay from all64 attempts. Use `start_bc_sac.ps1`. Rendering is stopped. Because all64 replay contains routes08/09, their SAC checks are seen-route evaluations; routes10/11 remain excluded from learning updates.

**Driving demo:** run `start_route_demo.ps1` for the trained SAC policy, A-to-B route selection, one borderless fullscreen window, map, boundaries and optional wheel feedback. The demo passes model actions directly to the driving environment.

**Earlier learned-actuator PPO experiment:** [DIRECT_WORKFLOW.md](DIRECT_WORKFLOW.md). The active training workflow is BC to SAC above.

**Current project direction:** the lighter simulator-state / built-in-expert
workflow is documented in [STATE_WORKFLOW.md](STATE_WORKFLOW.md). It has its own
route-disjoint benchmark and commands. This file retains the earlier camera/PS4
workflow for future perception work.

This package implements a fixed-route experiment using human PS4 demonstrations,
behavioral cloning (BC), and PPO initialized from BC. It is separate from the older
pedal collector. Use this recorder for the primary experiment: it shares the
environment, action timing, and observation processing with training/evaluation.

**Training needs human demonstrations.** Installation and smoke tests do not
produce trained policies or evidence that RL improves driving. Do not substitute
random/autopilot rollouts for the requested human dataset.

## Environment and commands

Run the commands below from `C:\Games\Carla\PythonAPI`. The project interpreter is
`..\.venv\Scripts\python.exe`; no activation is needed. CARLA 0.9.16 and pygame
are inherited from the existing Python installation. All new packages live in
the project `.venv`.

To recreate the environment from `C:\Games\Carla`:

```powershell
python -m venv --system-site-packages .venv
.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -m pip install -r PythonAPI/learning/requirements.txt
```

Start **one** CARLA server. Do not run other scripts that tick/control the same
world concurrently. The environment owns synchronous mode and Traffic Manager
port 8000, restoring world settings and destroying its actors on normal exit.

```powershell
# From C:\Games\Carla; use a separate terminal.
.\CarlaUE4.exe -quality-level=Epic -RenderOffScreen -nosound -dx12
```

The laptop recording session was verified with Epic quality and DirectX 12.
Low quality crashed during camera startup, and DirectX 11 camera capture timed out.
If off-screen startup is unreliable, omit `-RenderOffScreen`.
Do not enable no-rendering mode: RGB observations require rendering. All learned
policies use two 320×180 RGB frames, speed normalized by 15 m/s, and six navigation
command flags. Physics is 20 Hz; one policy action lasts two ticks (10 Hz).

```powershell
..\.venv\Scripts\python.exe -m learning doctor
..\.venv\Scripts\python.exe -m learning freeze
..\.venv\Scripts\python.exe -m learning smoke --resets 3 --steps 20
..\.venv\Scripts\python.exe -m unittest discover -s learning/tests -v
```

`freeze` refuses to overwrite an existing benchmark. It enumerates spawn pairs,
selects the shortest 300–500 m route with left/right turns and a signalized
junction, and freezes endpoints, route points, map checksum, camera settings,
and disjoint scenario seed pools in `learning/artifacts/benchmark.json`.
Global options precede the subcommand, e.g. `-m learning --port 2002 smoke`.

Eight NPC cars are spawned, including a lead car 25 m along the route. Pedestrians
are excluded. Ordinary NPCs target 20 km/h; the slow-lead scenario targets 12 km/h.
Traffic lights use a reproducible frozen schedule: each arm gets 20 s green,
3 s yellow, and 2 s all-red in sequence. Red-light scenarios begin with 20 s
all-red. This controlled timing is part of the benchmark, not CARLA's default.
Seeds provide controlled initial conditions, not a guarantee of bitwise simulator
determinism across machines or CARLA versions.

## Human demonstrations

Check the PS4 mapping first:

```powershell
..\.venv\Scripts\python.exe examples/gamepad_input.py
..\.venv\Scripts\python.exe -m learning collect --scenario train-00
```

- Left stick: steering. R2: throttle. L2: brake. Brake takes precedence above 5%.
- Drive to the route endpoint and stop. The HUD displays command and distance.
- F flags questionable samples. P freezes simulation and recording together;
  it never creates an unmarked gap in observation/action timing. Escape aborts.
- A controller disconnect aborts the attempt and applies full brake.
- Each transition references previous/current/next images and contains the
  **pre-action** observation and applied action. A reset duplicates only its first
  frame, never the previous episode's frame.

Collect one reviewed successful attempt per scenario:

| Scenario IDs | Purpose | Count |
|---|---|---:|
| `train-00` … `train-39` | BC training | 40 |
| `val-00` … `val-09` | Offline validation | 10 |
| `test-00` … `test-09` | Offline final metrics | 10 |
| `recovery-00` … `recovery-19` | One recovery-data round if needed | 20 |

Inspect frames, `transitions.jsonl`, `meta.json`, and `metrics.json` after each
attempt. Then explicitly accept it; unsuccessful attempts cannot be accepted:

```powershell
..\.venv\Scripts\python.exe -m learning review learning/artifacts/demos/train-00-TIMESTAMP --accept
# To reject a previously accepted attempt, omit --accept.
..\.venv\Scripts\python.exe -m learning build
```

The builder rejects duplicate accepted scenarios, missing frames, wrong manifests,
and online-validation/evaluation scenarios. Flagged transitions and the following
frame stack are excluded. Legitimate traffic waits are retained. No frame-level
random split is used. BC requires the full 40/10/10 minimum.

Legacy pedal logs can be audited with `legacy-audit INPUT.csv --out pairs.json`.
This reconstructs frame-t/control-(t+1) pairs only across contiguous valid rows.
Legacy episodes lack the frozen scenario identities and are deliberately not
admitted into the primary experiment. The old builder also now preserves
stationary red/yellow-light and stopped-lead-vehicle waits.

## Train and resume

```powershell
..\.venv\Scripts\python.exe -m learning train-bc --out learning/artifacts/bc --seed 0
# Resume interrupted BC using exactly the same dataset:
..\.venv\Scripts\python.exe -m learning train-bc --out learning/artifacts/bc --seed 0 --resume
```

BC uses the same actor class as PPO, equal-weight two-action MSE, balanced
brake/turn/ordinary sampling, Adam 1e-4, batch size 64, up to 50 epochs, and
eight-epoch patience. Brightness/contrast vary ±10% consistently across the frame
pair. No flipping is applied. Every five epochs, ten separate validation scenarios
select `best.zip` by success, completion, then fewer violations.

Read `selection.json`. If `recovery_required` is true, collect the 20 recovery
episodes, rebuild the dataset, and retrain into a **new** output directory. PPO
refuses to start below 70% validation success. If recovery retraining still misses
the gate, investigate failures instead of presenting an unqualified RL run.

```powershell
..\.venv\Scripts\python.exe -m learning train-rl --bc learning/artifacts/bc/best.zip --out learning/artifacts/ppo-seed0 --seed 0
..\.venv\Scripts\python.exe -m learning train-rl --bc learning/artifacts/bc/best.zip --out learning/artifacts/ppo-seed1 --seed 1
..\.venv\Scripts\python.exe -m learning train-rl --bc learning/artifacts/bc/best.zip --out learning/artifacts/ppo-seed2 --seed 2
# Resume one interrupted run:
..\.venv\Scripts\python.exe -m learning train-rl --bc learning/artifacts/bc/best.zip --out learning/artifacts/ppo-seed0 --seed 0 --resume
```

Run sequentially because there is one server. Defaults are 200,000 decisions,
rollouts of 1,024, batch size 64, five PPO epochs, learning rate 3e-5, gamma .99,
GAE .95, clip .1, KL target .01, and initial standard deviation .1. SB3 completes
whole rollouts, so the last rollout may extend the requested budget by up to
1,023 decisions. Validation runs at the first rollout boundary after each 10,000
decisions. The encoder stays frozen throughout this initial experiment. The value
network is fresh. `transfer.json` records the checked action-equivalence error.

Validation reuses the same server only between rollouts and explicitly resets
the training observation afterward. `last.zip` is resumable; `best.zip` is selected
using validation only. Resume restores weights/optimizer/timestep count but starts
a fresh simulator episode, not an exact mid-episode replay. Infrastructure failures
stop training and preserve its checkpoint; fix the server then resume. Evaluation
retries the exact scenario up to twice and refuses to silently omit failures.

## Evaluate and compare

Only after freezing model selection:

```powershell
..\.venv\Scripts\python.exe -m learning offline-metrics --model learning/artifacts/bc/best.zip --out learning/artifacts/bc/offline-test.json
..\.venv\Scripts\python.exe -m learning evaluate --model learning/artifacts/bc/best.zip --out learning/artifacts/eval-il --videos
..\.venv\Scripts\python.exe -m learning evaluate --model learning/artifacts/ppo-seed0/best.zip --out learning/artifacts/eval-ppo0 --videos
..\.venv\Scripts\python.exe -m learning evaluate --model learning/artifacts/ppo-seed1/best.zip --out learning/artifacts/eval-ppo1
..\.venv\Scripts\python.exe -m learning evaluate --model learning/artifacts/ppo-seed2/best.zip --out learning/artifacts/eval-ppo2
..\.venv\Scripts\python.exe -m learning compare --il learning/artifacts/eval-il/episodes.json --rl learning/artifacts/eval-ppo0/episodes.json learning/artifacts/eval-ppo1/episodes.json learning/artifacts/eval-ppo2/episodes.json --out learning/artifacts/comparison
..\.venv\Scripts\python.exe -m learning human-metrics --out learning/artifacts/human
```

Final evaluation uses the same 30 held-out scenarios: ten ordinary, ten slow-lead,
ten red-light. Human aggregate includes unsuccessful completed attempts to avoid
reporting only the successful demonstration subset; it is descriptive and not a
paired comparison against held-out model scenarios.

Outputs include episode CSV/JSON, per-step telemetry, success/completion/safety
metrics, success-only travel time, lane errors separated by junction, speed
compliance, comfort, and inference latency. `comparison/report.md` and JSON report
paired bootstrap success differences (10,000 resamples, fixed seed), Wilson 95%
success intervals, and mean/std across PPO seeds. Episode-mean summaries of p95
lane error are labeled explicitly; they are not pooled frame-level percentiles.

Jerk is calculated after a centered five-sample moving average with edge padding,
then two numerical time derivatives at 0.1 s. Steering change is per second.
Speeding means above min(25 km/h, posted limit) by more than 1 km/h. Red-light
violations require forward stop-line crossing inside its lane; waiting near a red
light is not a violation. Invalid simulator attempts are logged separately.

The goal is 80% clean success. Improvement claims require the measured paired
results; a reward increase alone is insufficient. This experiment demonstrates
performance on one route, not unseen-route or real-world autonomous driving.
