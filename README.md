# CARLA driving research and simulator controls

This repository contains the CARLA imitation and reinforcement learning workflows, the Windows controller client, and the STM32 firmware for the simulator wheel and pedals.

Start with [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the final experiment results,
exact environment, artifact download/restore procedure, rerun commands and known
limits. Datasets, models and replay buffers are stored separately from Git.

## Screenshots

### Town02 driving demo

![CARLA chase camera with lane boundaries, traffic signal status, and a route minimap](docs/screenshots/town02-driving.png)

The hybrid demo shows the planned route and its stop point alongside the chase-camera view.

### A-to-B route picker

![Town02 route picker displaying a 272-meter route from A to B](docs/screenshots/route-picker.png)

Choose a start and destination, add waypoints, and preview the route before driving.

### Parking target

![CARLA parking bay with a yellow boundary and a blue heading arrow](docs/screenshots/parking-bay.png)

The parking overlay marks the target bay and the required final heading.

## Learning and evaluation

[PythonAPI/learning](PythonAPI/learning/README.md) contains the environment, data collection, training, policy evaluation, route demos, and tests. The [BC + SAC workflow](PythonAPI/learning/BC_SAC_WORKFLOW.md) covers behavioral cloning and off-policy reinforcement learning. The [state workflow](PythonAPI/learning/STATE_WORKFLOW.md) covers the simulator-state benchmark. See the learning README for the PilotNet and earlier PPO workflows.

Use CARLA 0.9.16 with the matching Python API. The learning README gives the Windows environment setup, dependency installation, and launch commands. Start one CARLA server before running a simulator workflow. Training that uses demonstrations requires a separately collected dataset. Running a demo with a trained policy requires the corresponding checkpoint.

## Controller and firmware

- [CARLA controller client](carla_controller/README.md) reads the USB joystick for manual driving and can send modeled steering feedback to the firmware over USB serial.
- [Sim Controller firmware](sim_controller/README.md) reads an AS5600 steering sensor, a potentiometer accelerator, and an HX711 brake load cell on an STM32F103 Blue Pill. It reports three USB joystick axes and provides a serial calibration console. The firmware README covers wiring, flashing, calibration, monitoring, and motor feedback.
- [Blue Pill pedal firmware](bluepill_pedals/src/main.cpp) and the [standalone load-pedal sketch](bluepill_loadpedal) are earlier pedal-only implementations. The [pedal calibration sketch](bluepill_pedals/src/calibrate_pedals.cpp) is included alongside them.

## Local dependencies and generated files

Supply your CARLA installation and restore datasets/checkpoints using the reproducibility guide. Firmware `platformio.ini` files are included; compiler toolchains and build caches remain local. Keep motor power off during flashing and follow the wiring and commissioning instructions in the firmware README.
