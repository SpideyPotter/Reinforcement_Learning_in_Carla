# Brief for the CARLA-side agent (Windows laptop)

Paste everything below the line into the agent on the Windows laptop.

---

I have a home-built sim-racing controller (steering wheel and pedals) on an STM32 Blue Pill, and
it's already flashed. I need a Python client for CARLA that reads this controller and drives the ego
vehicle in CARLA. Please build it in a new folder (e.g. `carla_controller/`).

## The controller, as Windows sees it

- A standard USB **HID joystick** (no driver needed). It shows up in `joy.cpl` ("Set up USB game controllers").
  - Product name: **"PRJ_IV Sim Controller"**, manufacturer "PRJ_IV"
  - USB VID:PID = **1EAF:0032**
- It's a composite device: the same USB cable also provides a **USB serial (COM) port**, which is a
  calibration console. **Don't open or use the COM port.** Calibration is done on the firmware side.
- Report layout: 8 buttons (currently always 0, reserved for future wheel buttons) and 3 axes,
  16 bits each, logical range 0..32767:

| HID usage | Meaning | Raw value | Typical pygame/SDL value |
|---|---|---|---|
| X | Steering | 0 = full left, 16384 = center, 32767 = full right | axis 0, -1..+1, 0 = center |
| Y | Accelerator | 0 = released, 32767 = floored | axis 1, -1 = released .. +1 = floored |
| Z | Brake | 0 = released, 32767 = full force | axis 2, -1 = released .. +1 = full |

- The steering axis already covers the wheel's full lock-to-lock range (default 900°, set in the
  firmware), so ±1 = full lock. Pedals already have deadzones and a brake curve applied in the
  firmware, so the client should map linearly by default.
- Report rate is up to 1 kHz. The brake updates more slowly (10 to 80 Hz, limited by the load-cell ADC).
- On a sensor fault, the firmware itself sends steering = center and brake = 0.

**Don't hard-code axis indices.** Verify them first: write a small `probe.py` that lists the
joysticks, finds the one whose name contains "PRJ_IV", and prints the live axis values. Then make
the axis indices and any inversions configurable (a config file or CLI flags). I'll run the probe
and tell you what I see.

## What to build

1. **Device discovery:** find the joystick by name (fall back to an index from the CLI). Give a
   clear error if it isn't found.
2. **Mapping to `carla.VehicleControl`:**
   - `steer` (-1..1): from the steering axis, with an optional steering gain or linearity setting
     and a small optional center deadzone (default 0).
   - `throttle` (0..1) and `brake` (0..1): convert the pedal axes from -1..1 to 0..1.
   - `reverse`, `hand_brake`, gear: there are no buttons yet, so use keyboard keys for now
     (e.g. R = toggle reverse, Space = handbrake, Esc = quit). Keep this in one place, so wheel
     buttons can be added later.
3. **CARLA client:** connect to `localhost:2000` (configurable), spawn or attach an ego vehicle and
   a chase camera, and show the camera in a pygame window with a small HUD: speed, steer,
   throttle, brake, reverse. Apply control every tick. Prefer synchronous mode with a fixed
   timestep (e.g. 0.02 s), and restore the world settings on exit.
4. **Safety:** if the joystick disconnects or stops updating, apply full brake and zero throttle,
   and show a warning on the HUD. Always destroy the actors you spawned, and restore the settings
   on exit (including Ctrl+C).
5. **Deliverables:** `probe.py`, the main client script, a config file with the axis mapping, a
   `requirements.txt` (pygame, numpy; the `carla` package must match the installed CARLA server
   version, so check the version first), and a short README with the commands to run.

Check which CARLA version is installed and which Python version its client package supports
before you write code. Older CARLA releases need a specific Python version.
