# PS4 collection and learning handoff

The custom wheel/pedal hardware is optional. The collector now accepts an
SDL-mapped controller with `--gamepad`: left stick steers, R2 accelerates,
L2 brakes. Keyboard Q toggles reverse, Space is handbrake, P pauses logging,
F flags bad data, and Escape saves/exits. Deadzones are 8% steering and 3%
triggers. Controls remain steer [-1,1], throttle/brake [0,1].

## Run

From `C:\Games\Carla\PythonAPI\examples`, with the existing Python environment:

The inspected Python 3.12 environment has CARLA and pygame, but is missing
`networkx`, required for route planning. Install the agent dependencies in your
chosen project environment before collecting A-to-B episodes:

```powershell
python -m pip install -r ../carla/agents/requirements.txt
```

```powershell
python gamepad_input.py
```

Connect the PS4 controller by USB first. Verify idle values are zero, left/right
reach -1/+1, and R2/L2 independently reach 100. SDL supplies semantic mappings,
so raw joystick axis numbers are not assumed. If multiple controllers are found,
use `--controller-index N` in both commands. If SDL does not recognize the device,
resolve its controller mapping before recording. Disconnect holds full brake and
ends route collection; reconnect and restart. Hardware operation is not yet verified.

Start `C:\Games\Carla\CarlaUE4.exe`, then collect:

```powershell
python collect_pedal_data.py --gamepad --route-episode --town Town02 --seed 42 --vehicles 0 --walkers 0 --cam-res 320x180 --episode-seconds 300
```

Each invocation collects one random planned A-to-B drive. Arrival within 5 m near
the route end is success; collision, leaving the route, lost input, or simulation
timeout ends it with a reason. Escape, N, and Backspace abort. Start/goal transforms
and final outcome are saved in meta.json; telemetry includes goal distance and
the terminal reason when logging is enabled. Paused logging can omit terminal
rows; consult metadata for the authoritative session result. Routes are random,
not a fixed benchmark pair; a seed alone does not guarantee identical traffic.

Without `--route-episode`, free driving still works, with a new episode ID when
the route changes. Existing pedal/serial options are preserved.

Collect multiple clean drives, varying seeds/routes, then build:

```powershell
python build_dataset.py --split-by episode --resize 320x180
```

Use `--sessions ID1 ID2 ...` to select reviewed sessions. The builder does not
automatically exclude unsuccessful sessions. Episode splitting keeps each whole
drive together across train/validation/test; use enough drives for all three sets.

## What exists and what remains

Existing code provides synchronized camera/telemetry recording, route commands,
quality filtering, future-waypoint labels, and dataset splits. No project-specific
behavioral-cloning trainer, learned-policy evaluator, or RL environment/trainer was
found in this checkout. Switching input devices does not implement those stages.

1. Collect and review controller demonstrations before spending time on RL.
2. Implement behavioral cloning with camera, speed, and navigation command as
   observations and applied steering/throttle/brake as targets. The collector logs
   the image AFTER applying that row's control: pair observation at frame t with
   control at t+1 within a continuous episode (never across pauses/resets). Exclude
   action/derived future-label columns from policy inputs to avoid label leakage.
3. Evaluate the cloned policy in closed-loop A-to-B drives using held-out routes,
   measuring success, collisions, and completion time.
4. Implement an RL environment with the same observations/action normalization,
   explicit reset/start/goal, termination and time-limit truncation. Initialize a
   compatible policy from cloning, then fine-tune with route-progress reward and
   collision/off-road penalties. Compare against the unchanged cloned baseline.

For a deadline, make controller collection and a closed-loop imitation baseline
the first deliverable. RL remains a separate implementation milestone.

Offline checks: `python -m unittest test_gamepad_workflow.py`.
