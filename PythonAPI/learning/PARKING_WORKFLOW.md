# Town02 parking collection

Run `PythonAPI/learning/start_human_recording.ps1` from the CARLA root. It starts
one offscreen CARLA server and a single fullscreen recorder, with one 1080p
chase camera, street minimap, light countdown, and optional explicitly armed FFB.

The destination is a 3.5 m by 7 m parking bay at (175, 205) in the real Town02
lot, entered from the east-side road. Follow the route into the lot, slow down,
and park facing north (-90 degrees). The map shows the yellow bay. Success
requires the entire vehicle footprint inside the bay, heading within 15 degrees,
speed below 0.15 m/s, and two seconds continuously stopped. Enter keeps a successful
drive; R retries. F enables feedback only when the wheel is near firmware center.

This is a separate task and frozen manifest at `learning/artifacts/parking/benchmark-reverse.json`.
The original state benchmark, its demonstrations, and its accepted drive remain
unchanged. Parking recordings go to `learning/artifacts/parking/human-sim-reverse`.
Thirty accepted development drives cover eight training and two validation starts,
with three signal offsets each. Two further starts remain held out for evaluation.
All routes share the parking destination; this does not test unseen parking lots.

From `C:\Games\Carla\PythonAPI`, the direct recording command is:

```powershell
..\.venv\Scripts\python.exe -m learning.human_record --manifest learning/artifacts/parking/benchmark-reverse.json --out learning/artifacts/parking/human-sim-reverse --input sim --ffb --fullscreen --plan full
```

BC/PPO/evaluation must use this parking manifest, not the original road manifest.
The legacy BasicAgent expert projects offroad waypoints back to the road network;
it is not a parking expert. Collect human demonstrations for this task.
The parking bay was checked by spawning and settling a Tesla without collision;
center and side rays along the lot approach found no obstacles at 1 m height.
These are geometry checks, not proof of a learned policy or a complete drive.

The driving view highlights the target bay with a yellow outline and translucent fill.
A cyan FRONT arrow shows the required facing direction. The bay turns green when
the complete car footprint fits and its heading is within tolerance; hold the brake
for two continuous seconds to finish. The overlay uses the existing camera only.


Q toggles forward/reverse below 1 km/h. The bottom-left number is speed in km/h.
The reverse benchmark has 29 state features and three actions: steering, signed
longitudinal pedal demand (negative is brake), and gear (+1 forward, -1 reverse).
Gear changes are ignored while moving above the threshold, including policy actions.
Original forward-only recordings remain untouched. The saved forward-only success
was migrated using known forward gear and forward speed, and is offered for review
on startup; it is not silently accepted. Use this manifest for BC/PPO and recording.
