# CARLA driving research and simulator controls

This repository contains the CARLA imitation and reinforcement learning workflows, the Windows controller client, and the STM32 firmware for the simulator wheel and pedals.

## Learning and evaluation

[PythonAPI/learning](PythonAPI/learning/README.md) contains the environment, data collection, training, policy evaluation, route demos, and tests. The [BC + SAC workflow](PythonAPI/learning/BC_SAC_WORKFLOW.md) covers behavioral cloning and off-policy reinforcement learning. The [state workflow](PythonAPI/learning/STATE_WORKFLOW.md) covers the simulator-state benchmark. See the learning README for the PilotNet and earlier PPO workflows.

Use CARLA 0.9.16 with the matching Python API. The learning README gives the Windows environment setup, dependency installation, and launch commands. Start one CARLA server before running a simulator workflow. Training that uses demonstrations requires a separately collected dataset. Running a demo with a trained policy requires the corresponding checkpoint.

## Controller and firmware

- [CARLA controller client](carla_controller/README.md) reads the USB joystick for manual driving and can send modeled steering feedback to the firmware over USB serial.
- [Sim Controller firmware](sim_controller/README.md) reads an AS5600 steering sensor, a potentiometer accelerator, and an HX711 brake load cell on an STM32F103 Blue Pill. It reports three USB joystick axes and provides a serial calibration console. The firmware README covers wiring, flashing, calibration, monitoring, and motor feedback.
- [Blue Pill pedal firmware](bluepill_pedals/src/main.cpp) and the [standalone load-pedal sketch](bluepill_loadpedal) are earlier pedal-only implementations. The [pedal calibration sketch](bluepill_pedals/src/calibrate_pedals.cpp) is included alongside them.

## Local dependencies and generated files

Supply your CARLA installation, datasets, and checkpoints locally. PlatformIO configuration and build files are local too. Restore your project's local `platformio.ini` before building or flashing the firmware. Keep motor power off during flashing and follow the wiring and commissioning instructions in the firmware README.
