# Camera + speed/navigation imitation

The CNN is NVIDIA PilotNet's five convolution stages. Its image embedding is fused with a learned embedding of thirteen whitelisted values: vehicle speed, GPS destination distance, navigation remaining distance, and five upcoming navigation waypoint coordinates in the vehicle frame (5, 10, 20, 30, 45 metres ahead). These are navigation instructions generated from the selected route and current pose, not target controls.

No lane-offset scalar, lane-heading error, traffic-light state/distance, object state, speed-limit oracle, previous controls, gear state, reward, completion outcome or future observation enters the model. Training uses the pre-action observation corresponding to each image.

The fusion head learns two bounded outputs: steering and signed longitudinal demand. Positive longitudinal demand maps to throttle and negative to brake; this defines the actuator encoding and prevents simultaneous pedals. There is no programmed path-following, speed-tracking, traffic-light or parking controller. Training loss combines three-control MSE with 0.5 times signed-longitudinal MSE. The latter gives a gradient across the pedal sign boundary.

Only routes 00–07 enter optimizer updates or sampler weighting. Entire routes 08 and 09 are reserved for validation loss, learning-rate scheduling and checkpoint selection, then closed-loop validation. They are not an untouched final test set. Town02 road sections may overlap between route IDs.

Images are the existing single-camera synthetic reconstructions, with the same JPEG preprocessing and 200x66 input resolution as the previous PilotNet experiment. The verified resized image cache is reused with a matching image-order audit; all targets and navigation values are rebuilt from the original source observations. Pedals are already normalized to 0–1.

Run directories are identified by `artifacts/activities/latest-fusion-pilotnet.txt`. Training source: `train_fusion_pilotnet.py`; model: `fusion_pilotnet.py`; closed-loop evaluation: `evaluate_fusion_pilotnet.py`. Training uses AdamW at 0.0001, at most 60 epochs and early stopping after 12 validation epochs without improvement. Validation uses the original frame distribution, without resampling. Training uses the earlier curve/brake/throttle balancing sampler.

The live CARLA evaluation uses six matched scenarios on routes 08 and 09, the same signal offsets, weather and destination-stop goal as earlier trials. Exact camera frames are paired with 0.1-second actions. PilotNet's learned outputs alone control the vehicle. Prior image-only PilotNet, state BC and state SAC results are retained for comparison; SAC had seen these routes in replay and has richer simulator observations.
