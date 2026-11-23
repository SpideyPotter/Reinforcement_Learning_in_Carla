# Town02: expert → optional imitation learning → PPO → evaluation

Town02 is the smaller map used for this first version. The state policy consumes
CARLA simulator information, so no RGB camera, image encoder, or rendered sensor
is required. This avoids the RGB crash observed on this installation and reduces
compute demand. It is **not** a camera-based driving policy.

## Current measured status

- The first expert drive completed in 30.9 simulation seconds without collision
  or red-light violation.
- After fixing route-tracker recovery at bends, the fresh development run
  `artifacts/state/expert-development-v3` completed **30/30** episodes successfully:
  24 training and six validation demonstrations. Earlier development folders are
  diagnostic runs; use **v3** for learning.
- The dataset contains 11,128 training and 4,705 validation transitions.
- The first BC run stopped at epoch 24. Its selected checkpoint is
  `artifacts/state/bc/best.zip`, but it achieved **0/6 closed-loop validation
  successes**. It is a baseline needing improvement, not a working driver.
- `artifacts/state/ppo-smoke` completed one live 1,024-decision PPO rollout/update
  from that BC model. This verifies execution/transfer only, not RL improvement.
- Held-out evaluation was subsequently run on 2026-11-16: the expert completed
  6/6 scenarios, BC completed 0/6, and the 1,024-step PPO checkpoint completed 0/6.
  Mean route completion was 99.2%, 57.5%, and 46.4%, respectively. Each learned
  checkpoint had four collision failures and two route-departure failures.
  See `artifacts/state/test-20261116/test-report.json` for the matched-scenario
  results, 18 passing tests, dataset checks, and verified actor cleanup.
  No RL improvement is established by this short smoke checkpoint. Improve BC
  using training/validation recovery demonstrations; do not tune on held-out data.

Run commands from `C:\Games\Carla\PythonAPI` using the existing project `.venv`.
Start one CARLA server at Low graphics; do not run another ticking client alongside
training. The environment enables no-rendering mode, 20 Hz synchronous physics,
and 10 Hz control, and restores settings when closed.

## Frozen benchmark

`learning/artifacts/state/benchmark.json` contains twelve Town02 routes, roughly
120–124 m long, each with at least one turn. Eight routes are for training, two for
validation, and two for held-out evaluation. Endpoints are not reused across these
routes. Roads may overlap: evaluation measures unseen A-to-B routes in the same
town, not unseen roads or towns. Each route has three fixed traffic-light offsets
and scenario seeds. Do not change the manifest after collecting data.

The initial milestone has **zero NPCs**, with traffic lights still active. For a
separate traffic experiment, create a new manifest with four NPCs; do not mix its
recordings or checkpoints into the zero-NPC benchmark:

```powershell
..\.venv\Scripts\python.exe -m learning.state_workflow --manifest learning/artifacts/state-traffic/benchmark.json freeze --npcs 4
```

The 27 normalized features are named in `state_env.FEATURES`: speed, speed limit,
goal distance, route distance remaining, signed lane offset, heading sin/cos,
five upcoming relative waypoints, nearest forward vehicle gap/closing speed,
traffic-light distance/state, and previous control. Actions are steering and
signed longitudinal demand in [-1,1]; negative demand maps to brake. This is a
normalized actuator command, **not a physical acceleration value in m/s²**.

## First milestone and expert collection

```powershell
# The benchmark is already frozen. For a NEW benchmark only:
..\.venv\Scripts\python.exe -m learning.state_workflow freeze

# One expert episode (choose a new output folder for each completed run):
..\.venv\Scripts\python.exe -m learning.state_workflow expert --pool train --limit 1 --out learning/artifacts/state/milestone-new

# All 24 training + six validation episodes:
..\.venv\Scripts\python.exe -m learning.state_workflow expert --pool development --out learning/artifacts/state/expert-development-new
```

The expert is CARLA `BasicAgent`, following the frozen waypoint sequence with
target speed at most 20 km/h. Terminal braking stops it within 5 m of B after
98% valid route completion. Episodes terminate on collision, red-light violation,
off-road/stuck failure, or successful stopped arrival; 300 s is a truncation.

Each JSON transition contains `observation`, `action`, `next_observation`, reward,
termination/truncation, and pre/post frame IDs. Every decision must advance exactly
two physics frames. Recordings include per-step metrics and all failed outcomes.
Only successful, schema/manifest-consistent, contiguous episodes are accepted for
imitation learning. `accepted` can be set false after manual quality review.

The milestone's `summary.json` and `run.json` are measured results. Do not interpret
one successful expert drive as evidence that a learned policy is successful.

## Your PS4 demonstrations

On this installation the Low preset repeatedly crashed in Unreal's
`FSkeletalMeshSceneProxy::GetMeshElementsConditionallySelectable` on the render
thread. Epic at 640x360 passed the same rendered test. Use
`learning\start_human_recording.ps1` to launch the visible recording session
with that workaround. Rendering stays enabled throughout visible environment
initialization; headless state training retains no-rendering mode. This is a
tested workaround, not a confirmed underlying engine fix.

Run these commands from `C:\Games\Carla\PythonAPI`, with CARLA running.
The existing BC checkpoint used CARLA BasicAgent demonstrations. Human collection
uses your controls exclusively and keeps its data and new model in separate folders.
Inputs remain simulator state; this is not camera-based imitation learning.

```powershell
..\.venv\Scripts\python.exe -m learning.human_record --check-controller
..\.venv\Scripts\python.exe -m learning.human_record --plan pilot
```

The pilot requests two training drives and one validation drive. It starts paused:
press Cross (X) to begin, steer with the left stick, accelerate with R2 and brake
with L2. Follow the green route and stop at the blue goal. Options pauses simulation;
Circle discards/retries. After SUCCESS, press Cross again to keep the drive and
advance. Failed drives are retained for diagnostics but excluded from training.
F flags an unsuitable drive; Escape quits from the recording panel. Simultaneous
pedals use brake precedence. Disconnecting invalidates an active recording.

Use `--plan full` to collect all training/validation scenarios; already-kept
scenarios are skipped. Held-out evaluation routes cannot be recorded here.
Transitions preserve pre-action state, your action and post-action state at 10 Hz.
Pausing freezes simulation; no idle filter removes legitimate traffic-light waits.

After keeping the pilot drives, train a fresh human-only policy and check it:

```powershell
..\.venv\Scripts\python.exe -m learning.state_workflow train-bc --data learning/artifacts/state/human-ps4 --source human_ps4 --out learning/artifacts/state/human-bc
..\.venv\Scripts\python.exe -m learning.state_workflow evaluate --model learning/artifacts/state/human-bc/best.zip --pool validation --out learning/artifacts/state/human-bc-validation
..\.venv\Scripts\python.exe -m learning.demo --model learning/artifacts/state/human-bc/best.zip --scenario route-08-0
```

Three drives test the workflow; they do not establish adequate training coverage.
Expand collection based on validation failures before final held-out evaluation
and PPO fine-tuning. `--source human_ps4` rejects accepted expert data.

## Imitation learning and reinforcement learning

```powershell
..\.venv\Scripts\python.exe -m learning.state_workflow train-bc --data learning/artifacts/state/expert-development-v3 --out learning/artifacts/state/bc --epochs 50

# Warm-start PPO with the selected imitation policy:
..\.venv\Scripts\python.exe -m learning.state_workflow train-rl --bc learning/artifacts/state/bc/best.zip --out learning/artifacts/state/ppo-seed0 --seed 0 --steps 200000

# Or skip imitation and train PPO from scratch:
..\.venv\Scripts\python.exe -m learning.state_workflow train-rl --out learning/artifacts/state/ppo-scratch0 --seed 0 --steps 200000

# Resume PPO after interruption:
..\.venv\Scripts\python.exe -m learning.state_workflow train-rl --out learning/artifacts/state/ppo-seed0 --resume --steps 200000
```

BC and PPO share the same bounded-mean 128/128 MLP actor and action interface.
Warm-start copies only actor parameters, keeps a fresh critic, and checks that
deterministic actions match. BC balances braking/turning/ordinary samples, trains
up to 50 epochs, and evaluates closed-loop every five epochs. Checkpoints are
ranked by success, completion, then violations, using validation routes only.
BC writes optimizer snapshots for inspection, but its CLI currently starts new
runs rather than resuming them. PPO has explicit resume support.

PPO rewards valid new route progress and stopped arrival, penalizing time, excess
speed, steering changes, collisions and violations. A longitudinal jerk penalty
uses acceleration filtered with EMA alpha 0.2: subtract
`0.02 × min(abs(jerk), 10) × 0.1` per decision. Reporting still uses the documented
five-sample centered filter for comparable offline comfort metrics. The recorded
expert rewards are not used by behavioral cloning. Do not claim reward increases
prove driving improvement.

## Fair evaluation

After checkpoint selection, run expert, BC, and PPO on the same untouched routes:

```powershell
..\.venv\Scripts\python.exe -m learning.state_workflow expert --pool evaluation --out learning/artifacts/state/eval-expert
..\.venv\Scripts\python.exe -m learning.state_workflow evaluate --model learning/artifacts/state/bc/best.zip --out learning/artifacts/state/eval-bc
..\.venv\Scripts\python.exe -m learning.state_workflow evaluate --model learning/artifacts/state/ppo-seed0/best.zip --out learning/artifacts/state/eval-ppo0
..\.venv\Scripts\python.exe -m learning compare --il learning/artifacts/state/eval-bc/episodes.json --rl learning/artifacts/state/eval-ppo0/episodes.json --out learning/artifacts/state/comparison
```

Report clean success, route completion, collisions/km, red-light violations per
encounter, successful travel time, lane error, speeding, jerk, steering-change
rate, and inference time. Summary JSON includes Wilson success intervals; paired
reports include bootstrap intervals. Six held-out episodes are a **small pilot**;
use more held-out routes/seeds and repeated PPO seeds for stronger conclusions.
Expert metrics use the identical scenario IDs and can also be compared with the
same report tool. Failed or invalid attempts are never silently counted as success.

Tests: `..\.venv\Scripts\python.exe -m unittest discover -s learning/tests -v`.

## Sim wheel collection with feedback

From `C:\Games\Carla\PythonAPI`, with one CARLA server running:

```powershell
..\.venv\Scripts\python.exe -m learning.human_record --input sim --ffb --fullscreen --plan full --out learning/artifacts/state/human-sim
```

Uses the verified `carla_controller/config.json` and saved `ffb_settings.json`.
Run CARLA with `-RenderOffScreen -dx12` (the launcher does this). The recorder
shows one fullscreen chase camera at 1920x1080 with an overlaid HUD. There is no
separate server viewport or control panel. RGB is display-only; recorded
observations remain simulator state and no camera images are saved.
Enter starts/keeps, P pauses, R retries, Escape quits. While driving, center the
wheel and press F to enable feedback; F again disables it. G flags an unsuitable
drive. Feedback starts off, updates in its own hidden 50 Hz serial process, and disarms
on pause, end, stale main-loop heartbeat, missing USB reports, or cleanup.
Feedback faults pause and flag the drive. Resume with P and explicitly rearm
with F after resolving the fault. Existing firmware limits remain unchanged.
Data is tagged `human_sim`; use `train-bc --source human_sim` for these recordings.

The driver view uses a top-right route map and a red STOP destination marker,
without a road route overlay. A signal banner shows simulation-time countdowns
from the same deterministic scheduler used to control the traffic lights; it
freezes while paused. Turn prompts follow upcoming route headings.

FFB serial reads consume available bytes immediately. The isolated process avoids
camera/UI Python stalls; timeout faults close the link and latch feedback off.
To recover: press F while paused to reconnect, P to resume, then center the wheel
and F to explicitly enable feedback. A flagged drive should be retried with R.

Firmware arming rejection (`center_or_sensor`) is a nonfatal warning: feedback
stays off and recording continues. Center the wheel within 5 degrees of the
firmware center, check sensors, and press F to retry explicitly. Rejected arming
does not flag the drive. Serial loss or faults during active feedback still
pause and flag the attempt. Session and FFB events are saved in
`human-sim/recorder.log`, including the exact pause reason.
