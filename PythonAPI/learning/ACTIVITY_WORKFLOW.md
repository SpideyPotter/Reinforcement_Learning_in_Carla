# Longer driving routes with automatic parking

Run `PythonAPI/learning/start_human_recording.ps1` from `C:\Games\Carla`.
It starts an offscreen CARLA server and one fullscreen recorder with a single
1080p camera, street map, traffic-light countdown, numeric speed and FFB.

Routes are 620–896 m and include left/right turns and signals, without lane
changes. Cyan boundaries show the allowed road corridor and parking maneuvering
area. Finish by parking the whole car inside the yellow bay, aligned with its
arrow, below 0.15 m/s for two seconds. Parking success is automatic.

There is no staging stop, mandatory reverse distance, or parking button.
Q toggles forward/reverse below 1 km/h whenever needed; gear remains recorded
for learning. Enter starts/keeps, P pauses, R retries, F enables feedback.

Current manifest: `learning/artifacts/activities/benchmark-parking.json`.
Current data: `learning/artifacts/activities/human-sim-parking`.
Earlier task manifests and recordings are preserved separately and never mixed.
Use the current manifest for recording, BC, PPO and evaluation. It has 29 state
features and three actions (steer, signed pedal demand, requested gear).

Eight training starts and two validation starts have three signal scenarios
each (30 development drives). Two starts are reserved for evaluation. Routes
share a tour and destination; this is not unseen-street or unseen-lot evaluation.
The time limit is 15 simulated minutes. A live diagnostic confirmed automatic
parking in forward gear without staging/reversing; it was not saved as a demo.
