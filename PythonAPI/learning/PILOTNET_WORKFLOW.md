# Image imitation learning: NVIDIA DAVE-2 / PilotNet

Run from `C:\Games\Carla\PythonAPI`:

```powershell
..\.venv\Scripts\python.exe -u -m learning.train_pilotnet --out learning/artifacts/activities/pilotnet-new-run
```

The latest run name is stored in `artifacts/activities/latest-pilotnet-run.txt`. Its directory contains `status.json`, `history.json`, `data-audit.json`, `best.pt`, `last.pt`, `validation-predictions.npz`, `baseline.json` and, once finished, `report.json`. Logs are under `artifacts/activities/job-logs`.

## Paper architecture and adaptations

Reference: Bojarski et al., *End to End Learning for Self-Driving Cars* (2016), https://arxiv.org/abs/1604.07316, Figure 4.

- Single image, 66 x 200 pixels; RGB is converted into YUV planes and normalized by fixed in-network operations.
- Valid convolutions: 24, 36, 48 channels with 5 x 5 kernels and stride 2, then 64, 64 channels with 3 x 3 kernels and stride 1. ReLU activations.
- Final convolutional feature map: 64 x 1 x 18 = 1152 values. The paper figure labels the flatten size 1164, which does not match that feature-map product; this implementation uses the actual tensor size.
- Fully connected: 100 -> 50 -> 10 -> output.
- The paper outputs inverse turning radius. This implementation adapts the last layer to three linear regression outputs: normalized CARLA steering, throttle and brake (raw recorded pedals are already 0–1; no percent conversion), supervised by the original human controls. Runtime output clipping is available via `PilotNet.controls`.
- AdamW, learning rate 0.0001, batch 256, maximum 40 epochs, learning-rate reduction on validation plateau, early stopping after eight epochs without improvement.
- Full-frame bilinear resize, with no crop, spatial shifts or synthetic recovery labels. This is not a full reproduction of the paper's three-camera data collection, recovery-view augmentation or original control target.

## Data and split

Only the 30 verified successful human drives are used. Reconstructed pre-action camera image i is paired with human action i. The initial unknown-pose pair and reverse pairs are excluded; reverse next states are also excluded. Source checksums, completed-image verification records and route identities are audited before training.

All three attempts from each of routes 00 through 07 are training data. All attempts from routes 08 and 09 are validation data, without random frame splitting. Validation frames are not sampled into training and are evaluated in their original distribution. Shared Town02 roads mean route-ID separation does not guarantee unseen road geometry.

Training uses a weighted sampler to emphasize curves, braking and throttle events. Weights are calculated from training data only. Validation model selection uses unweighted mean squared error across the three normalized controls, with separate steering, throttle and brake MSE/MAE and per-route reporting. A constant predictor based only on training-set mean controls is reported as a baseline.

## Interpretation

Only pixels enter the network. It receives no route command, speed, past controls or privileged simulator observations. The same image can correspond to different route intentions or speed-dependent pedal choices, which a single-frame image-only model cannot always distinguish. The images are synthetic reconstructions from saved position/yaw, not original camera footage. Validation losses are offline prediction measurements; they do not establish closed-loop driving or parking success. No simulator driving controller is used in training.
