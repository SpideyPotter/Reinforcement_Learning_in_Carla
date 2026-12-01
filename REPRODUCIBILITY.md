# Reproducing the completed CARLA project

Archive date: 1 December 2026. This is the final handoff for the learning project,
USB steering/pedal controller, and firmware. Preserve the Git commit **and** the
separate artifact archive. Git alone does not contain trained models or datasets.

## 1. What to preserve

The existing repository is `https://github.com/SpideyPotter/Reinforcement_Learning_in_Carla.git`.
The source at the start of this handoff was commit `e0057e9`; this document and
the archive tooling are subsequent changes. Record `git rev-parse HEAD` after
committing the handoff. Do not substitute the older `PRJ_IV-artifacts.zip` for
the final archive: it predates the completed camera models and SAC seed study.

Large artifacts are collected in `large_artifacts/carla-2026-12-01/`, ignored by
Git. The companion Drive folder is:

[CARLA Project - Reproducibility Artifacts - 2026-12-01](https://drive.google.com/drive/folders/1jWnSpmpTjOymNQ2JxxAIg28mnhy4hmMs)

The user will upload this folder manually. No payload was uploaded by the agent:
the connector rejected the first file because of its 100 MB upload limit.
The existence of the Drive folder does not establish a completed remote backup.
Keep all `payload-*.zip`, `manifest.json`, `SHA256SUMS.txt`, and `verification.json`.
`reproducibility/artifact-manifest.json.gz` records every original relative path,
byte count, SHA-256, and containing archive. Duplicate content is stored once.
This is a gzip-compressed copy of the archive folder's plain `manifest.json`.
ZIP entries are SHA-256 names; **use the restore script**, not manual extraction.

Archive scope includes every saved learning artifact (all runs, models, replay
buffers, caches, images, telemetry, logs, manifests and source snapshots), original
recordings, older pedal datasets, outputs, the historical `docu` handoff/chats,
the matching CARLA wheel, and the local USBComposite firmware library. Originals
are left in place. The older `PRJ_IV` copy and pre-existing share ZIPs are redundant
handoffs and are not repackaged. The CARLA engine/maps, `.venv`, PlatformIO compiler
toolchains and build caches are external dependencies, not part of this backup.

## 2. Restore on another Windows machine

Use Windows x64, CPython **3.12.10**, CARLA **0.9.16**, and a GPU/driver capable of
running that CARLA build. The bundled API is CPython 3.12 Windows x64. Install the
same CARLA release with Town02 and its PythonAPI assets. The original machine
used an RTX 5070 Ti Laptop GPU; the state SAC pipeline itself trains on CPU with
two Torch threads. Exact simulator trajectories across hardware are not promised.

Clone the repository, then place its project files into the CARLA installation
root (originally `C:\Games\Carla`) without replacing the engine. Alternatively,
clone directly into a new folder and add the CARLA distribution there. The root
must contain `CarlaUE4.exe`, `PythonAPI`, `sim_controller`, and this document.

Download the complete artifact folder to a separate location, then run from the
project root, using your installed Python before creating the virtual environment:

```powershell
py -3.12 reproducibility/archive_project.py verify --folder D:\CARLA-artifacts
py -3.12 reproducibility/archive_project.py restore --folder D:\CARLA-artifacts --root C:\Games\Carla
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install .\PythonAPI\carla\dist\carla-0.9.16-cp312-cp312-win_amd64.whl
& .\.venv\Scripts\python.exe -m pip install -r .\reproducibility\requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

The normalized lock pins the packaging-time environment, including Torch
`2.11.0+cu128`, SB3 `2.7.1`, Gymnasium `1.2.3`, NumPy `1.26.4` and pygame `2.6.1`.
`environment-pip-freeze.txt` retains the original installed wheel reference, which
points at an obsolete `D:` path; do not install that raw freeze verbatim.
`environment.json` records the current Python/OS. Historical run evidence and
`PythonAPI/learning/environment-lock.txt` remain intact. A complete offline
reinstall also requires downloading Python package wheels and the CARLA/driver/
PlatformIO installers; those installers have not been mirrored here.

Run learning commands from `C:\Games\Carla\PythonAPI`:

```powershell
Set-Location C:\Games\Carla\PythonAPI
$py = '..\.venv\Scripts\python.exe'
$env:PYTHONPATH = (Resolve-Path '.\carla').Path
& $py -c "import carla, torch, stable_baselines3; from agents.navigation.global_route_planner import GlobalRoutePlanner; print(carla.__file__, torch.__version__)"
& $py -m unittest discover -s learning/tests -v
```

The local `PythonAPI/carla/agents` helpers are included in Git because route
planning imports them separately from the binary wheel. On a different root,
adapt `Set-Location` and any historical absolute paths. Source defaults otherwise
use paths relative to `PythonAPI`. Preserve artifact names: several study/video
scripts deliberately reference the original dated run.

## 3. Confirm saved evidence before rerunning

These commands require the restored artifacts, but no CARLA server. They write
verification/derived reports into the restored run; retain the archive as the
immutable original.

```powershell
& $py -m learning.verify_bc_sac --run learning/artifacts/activities/bc-sac-20261122-155742
& $py -m learning.verify_pilotnet --run learning/artifacts/activities/pilotnet-20261122-233815
& $py -m learning.verify_fusion_pilotnet --run learning/artifacts/activities/fusion-pilotnet-20261123-004229
& $py -m learning.score_sac_destination --run learning/artifacts/activities/bc-sac-20261122-155742
```

Read the run's archived `code/`, manifest, audit, settings, status, checkpoint and
report together. Current source is the final project state; per-run snapshots
identify code actually used by that run. Evidence verification reproduces saved
calculations; it does not perform a fresh driving evaluation.

## 4. Launch and reproduce the main state experiment

Start one CARLA server from the project root in a separate terminal:

```powershell
.\CarlaUE4.exe -quality-level=Epic -RenderOffScreen -ResX=960 -ResY=540 -nosound -dx12
```

Use Epic/DX12 for camera jobs: earlier local Low-quality and DX11 capture attempts
failed. Omit `-RenderOffScreen` if necessary. Do not use no-rendering mode for RGB
jobs. Run only one recording, rendering, demo, or training clock owner at a time.
Learning uses RPC port 2000, Traffic Manager port 8000, synchronous 20 Hz physics
and 10 Hz decisions. Use the restored manifests rather than regenerating them.
The final state experiment uses Town02, ClearNoon and zero NPC traffic; the older
camera/PPO README describes a different benchmark with NPCs.

From `PythonAPI`, choose a fresh output directory for each new experiment:

```powershell
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
& $py -u -m learning.bc_sac_workflow --out "learning/artifacts/activities/bc-sac-reproduction-$stamp"
# Resume only this run's paired model/replay checkpoint:
& $py -u -m learning.bc_sac_workflow --out "learning/artifacts/activities/bc-sac-reproduction-$stamp" --resume
```

Run the resume line only after interruption. The source manifest is
`activities/benchmark-parking.json`; input demonstrations are `human-sim-parking`.
The workflow trains BC, selects its actor on validation routes, prefills replay,
warms critics, trains SAC for 200,000 new online decisions, and saves milestone
evaluations, final evaluations, paired models/replay and methodology evidence.
Resume restores optimizer/replay/timestep state but starts fresh simulator
episodes; it is not bit-identical mid-episode continuation.

The final model has 29 simulator-state inputs, two 256-unit ELU hidden layers,
and tanh steering/signed longitudinal outputs. Positive longitudinal demand is
throttle; negative is brake; forward gear is fixed. Previous-control inputs are
masked. There is no programmed steering/PID/parking controller supplying actions.
Hyperparameters and implementation details are in
`PythonAPI/learning/BC_SAC_WORKFLOW.md` and `bc_sac*.py`.

All 64 source attempts contribute 119,606 forward-compatible replay transitions
from 120,575 rows; 969 reverse/gear-switch rows are excluded. BC uses only 24
accepted training drives on routes 00–07 and six accepted validation drives on
08–09, yielding 56,609/12,420 audited BC samples. SAC replay includes routes
08–09, so those are seen-route checks. Routes 10–11 are excluded from updates,
but share Town02 roads and prior development exposure.

For the three-seed comparison (five new jobs plus original BC→SAC seed 1):

```powershell
& $py -u -m learning.sac_seed_study --out "learning/artifacts/activities/sac-study-reproduction-$stamp"
```

This reuses the original dated BC checkpoint, normalization, replay and manifests.
It compares the complete human-data pipeline against online SAC from scratch,
not BC initialization alone. See `SAC_SEED_STUDY.md` for resume behavior/settings.

## 5. Expected results and limits

- Original BC→SAC seed 1: strict parking remained **0/6** on routes 10–11.
  Retrospective destination-stop rescoring gives **6/6**, 99.79% mean completion.
  Routes 08–09 give 6/6 and 99.76%. The BC baseline gives 0/6 in both groups.
  Destination-stop means >=95% completion, <=2 m from goal, <0.15 m/s for 2 s,
  with collision, red-light and offroad failure checks retained. This is a changed
  evaluation goal, not successful bay parking or new independent evaluation.
- A separate live route-10-0 confirmation and video exist. Seed 1 was the
  successful seed, not representative of every trained seed.
- Completed study `sac-seed-study-20261123-024351/RESULTS.md`: held-out destination
  success averages **33.333%** across BC→SAC seeds, with completion **39.995%**
  (seed range 9.532–99.793%). Scratch success and completion are 0% for all three
  seeds. Min/max describe seed variation, not confidence intervals.
- Image-only PilotNet `pilotnet-20261122-233815`: 27 epochs, best epoch 19,
  87,205 image/control pairs (70,638 train; 16,567 validation). Closed-loop
  `pilotnet-eval-20261123-002219`: 0/6 success, 0.59% mean completion; conflicting
  pedal outputs are a recorded failure.
- Fusion `fusion-pilotnet-20261123-004229` receives images plus 13 permitted
  speed/navigation values. Its evaluation `fusion-pilotnet-eval-20261123-004705`
  was stopped by the user after four completed timeouts at 0% completion;
  **four of six planned episodes completed**, not a complete six-case result.

Use each original report for safety/comfort/violation metrics. Zero collisions
while stationary does not establish successful driving. Speeding persists in the
successful SAC run. These experiments do not establish unseen-town or real-world
driving. Earlier expert-state, hybrid and PPO runs are separate experiments.

## 6. Camera reconstruction and image-model training

The images are synthetic reconstructions from recorded poses, not original
camera footage. All 30 accepted drives have 88,204 images and 88,174 labelled
transitions; subsequent filtering yields 87,205 eligible training/validation
pairs. Re-rendering needs CARLA; offline network training does not.

```powershell
& $py -m learning.rerender_batch --out "learning/artifacts/activities/rerender-reproduction-$stamp"
# Training below uses the already restored, verified original rerendered-camera dataset:
& $py -m learning.train_pilotnet --out "learning/artifacts/activities/pilotnet-reproduction-$stamp" --reuse-cache learning/artifacts/activities/pilotnet-20261122-233815
& $py -m learning.train_fusion_pilotnet --out "learning/artifacts/activities/fusion-reproduction-$stamp" --reuse-cache learning/artifacts/activities/pilotnet-20261122-233815
& $py -m learning.evaluate_fusion_pilotnet --model learning/artifacts/activities/fusion-pilotnet-20261123-004229/best.pt --out "learning/artifacts/activities/fusion-eval-reproduction-$stamp"
```

Train routes 00–07; validation/model selection routes 08–09. No random frame
split. See `PILOTNET_WORKFLOW.md` and `FUSION_PILOTNET_WORKFLOW.md`. If regenerating
images, pass that new dataset via each trainer's `--data` option and omit cache
reuse unless its audit matches. Re-rendering cannot promise identical raster
pixels across different driver/engine builds; preserve the archived images.

## 7. Demo, recording, controller and firmware

```powershell
& $py -m learning.learned_demo --sac --manifest learning/artifacts/activities/bc-sac-20261122-155742/destination-only-manifest.json --model learning/artifacts/activities/bc-sac-20261122-155742/sac-200000.zip --fullscreen --pick-route
& $py -m learning.record_sac_video --scenario route-10-0 --out "learning/artifacts/activities/video-reproduction-$stamp"
& $py -m learning.human_record --input sim --fullscreen --plan full --manifest learning/artifacts/activities/benchmark-parking.json --out "learning/artifacts/activities/human-new-$stamp"
```

These commands leave optional FFB off by default. Hardware is required for new
human collection, not the learned demo. Use a fresh timestamp for each collection
batch. New data is not automatically included in the fixed original training
dataset. `carla_controller/README.md` covers HID detection, axes and calibration;
`config.json` preserves VID 7855/PID 50 and three verified axes. Its manual-client
map/timing settings are separate from the learning benchmark.

Firmware build definitions are now tracked at `sim_controller/platformio.ini`
and `bluepill_pedals/platformio.ini`. Use `pio run -d sim_controller -e bluepill`
for the final controller and the documented upload port for flashing. The final
controller uses AS5600 steering, potentiometer throttle, HX711 brake, HID plus
serial, and the Maple core. Wiring and commissioning are in its README. Keep
motor power off while flashing and use the documented hardware cutoff.

PlatformIO platform/toolchain versions and upstream USBComposite revision were
not pinned in the original project. The exact locally available USBComposite
source is preserved in the artifact archive under `sim_controller/.pio/libdeps`;
use it as a local `lib_deps` path if upstream changes. Fresh online PlatformIO
resolution is not a byte-identical firmware build guarantee. Calibration stored
in the physical board's flash is not captured by source backup: recalibrate using
the serial console. Do not claim final hardware validation from software tests.

The saved USBComposite checkout's master revision was
`6018e312a667d082358b2b6dd7593fbac90daac3` when inspected for this handoff;
the archived working-tree files preserve the locally available source itself.

## 8. Rebuild the archive and provenance

From the project root, with simulator/training/recording jobs stopped:

```powershell
& .\.venv\Scripts\python.exe reproducibility/archive_project.py build --folder D:\new-carla-artifact-archive
& .\.venv\Scripts\python.exe reproducibility/archive_project.py verify --folder D:\new-carla-artifact-archive
```

Build refuses an existing destination; restore refuses to replace different
files. Verification checks archive hashes and every unique decompressed payload.
Manifest paths are validated before restoration. Check the final
`reproducibility/validation.txt` for what was actually checked during this handoff.

Sources reviewed: the live **Check RL dataset scripts** chat (including later
camera, seed-study and video work); **Gather project docs and code**; historical
exports in `docu/chats`; final workflow source and saved run reports. Chat exports
are historical context, not executable instructions. Results/files take precedence
over old plans. Unknown driver identities, recording wall-clock hours and final
physical costs/validation are not inferred from episode counts.
