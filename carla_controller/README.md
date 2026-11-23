# CARLA wheel client (Windows)

Verified installation: CARLA 0.9.16; CPython 3.12.10 x64. The bundled
`carla-0.9.16-cp312-cp312-win_amd64.whl` is specifically for Python 3.12 x64.
Run these commands in PowerShell from `C:\Games\Carla`:

```powershell
./.venv/Scripts/python.exe -m pip install -r carla_controller/requirements.txt
./.venv/Scripts/python.exe carla_controller/probe.py
# If Windows uses a generic joystick name, use the index printed by the probe:
./.venv/Scripts/python.exe carla_controller/probe.py --joystick-index 0
```

Move only one control at a time. Record the steering axis at left/center/right,
and each pedal at released/pressed. Update `config.json` axis numbers and
`invert` flags so steering left is -1, right is +1, and both pedals release at
-1 and press at +1. The supplied mapping is provisional, not measured.
Set `joystick_index` to 0 if the PRJ_IV name is unavailable. Only after checking
all three controls, set `mapping_verified` to true.

```powershell
./CarlaUE4.exe -quality-level=Low -windowed -ResX=640 -ResY=360 -nosound
# Optional camera preview before verifying mapping (always holds full brake):
./.venv/Scripts/python.exe carla_controller/drive.py --preview
./.venv/Scripts/python.exe carla_controller/drive.py --joystick-index 0 --map Town10HD_Opt
```

The client loads Town10HD_Opt (changing maps resets the simulation), spawns a car
and chase camera, and starts with full brake. Release the accelerator and press
Enter in the camera window to arm. R toggles reverse below 1 km/h; hold Space
for handbrake; Esc, closing the window, or Ctrl+C exits. After a USB fault,
release the accelerator and press Enter again. Only one client may own the
synchronous tick. No traffic is spawned. CLI supports `--host`, `--port`,
`--map`, `--attach ACTOR_ID`, `--config`, and `--seconds` for bounded testing.
Attached vehicles are left stopped with full brake and autopilot disabled.

Mapping is linear by default. Optional steering deadzone, gain, and positive
exponent are configured in JSON. Exponent >1 softens steering near center.
The firmware already calibrates pedals; no additional pedal curve is applied.

HIDAPI reads only the joystick HID interface for VID:PID 1EAF:0032, not the
composite serial console. The report watchdog brakes on disconnect/read errors
or 0.5 seconds without an actual report, even when axis values stay constant.
Firmware must send periodic reports while stationary; otherwise the client
intentionally refuses to stay armed. HID identity must be available and unique.
pygame supplies axis values and keyboard input. Configurable SDL index selection
must refer to this same physical controller. Camera stalls also disarm driving.

Normal exits and Python exceptions destroy spawned actors and restore world
settings. Forced process termination, server crashes, or an unresponsive CARLA
RPC can prevent client cleanup; restart the server if settings remain stuck.
The map loaded for the drive is retained on exit.


## Modeled steering feedback

### Live tuning dashboard

`drive.py --ffb` now includes a 360-pixel control panel beside the camera.
Use your usual launch command; no firmware reflash is needed:

```powershell
C:\Games\Carla\.venv\Scripts\python.exe C:\Games\Carla\carla_controller\drive.py --ffb --host 127.0.0.1
```

Drag the sliders while driving, or use Up/Down to select and Left/Right to adjust:

- **Overall strength (0–100%)** limits the fraction of the firmware's 75% PWM
  ceiling. 100% retains the tuning previously tested; it does not mean 100% PWM.
- **Centering (0–200%)** scales the spring force.
- **Damping (0–300%)** scales resistance to wheel movement.
- **Speed effect (0–200%)** scales the additional centering from vehicle speed.
- **Center neutral zone (0–5 degrees)** controls the noise-free region at center.

Changes apply live and blend over about 200 ms. Reducing the overall strength
limit takes effect immediately, including zero. These controls do not rearm
feedback. **F** still toggles feedback; **FFB OFF** only disables it. After a fault,
the normal center-and-rearm process remains required. High spring/low damping
settings can cause oscillation; the Reset button restores the previously tested
defaults. Firmware timeouts, travel limit and 75% cap remain in force.

The dashboard shows vehicle speed, wheel angle/velocity, signed motor PWM,
applied throttle/brake, arming state, link/fault warnings, and a rolling angle/PWM
graph. PWM is a duty-cycle reading, not measured torque or current. Telemetry is
polled even with feedback disabled, using the driver's single serial connection.
Do not open the calibration dashboard at the same time.

Click **Save** or press **Ctrl+S** to persist tuning in `ffb_settings.json` next to
the scripts. Saving happens in a background worker using an atomic file replace.
**Reset** restores defaults live; click Save afterward to keep that reset.
Unsaved changes last only for the current session. The check script also loads
saved settings. `--ffb-settings PATH` selects another file and `--no-dashboard`
keeps the original camera-only layout while using saved tuning.

### Connection and driving

After flashing the new feedback firmware, close the calibration dashboard/serial
monitor and run:

```powershell
./.venv/Scripts/python.exe carla_controller/drive.py --ffb
# Optional explicit USB console selection: --ffb-port COM19
```

The existing mapping verification requirement remains. Enter arms driving; with
the wheel centered within 5 degrees, F separately enables feedback. F disables it
again. Preview mode never enables feedback. Feedback opens the controller's USB
serial console only with `--ffb`; HID inputs remain unchanged. `pyserial` is added
to requirements. The FT232 adapter is for flashing, not feedback communication.

The effect is a modeled spring plus filtered wheel-velocity damping, with spring
strength increasing modestly with vehicle speed.
At rest, 20 degrees of deflection requests about 78% of the firmware PWM ceiling
and 26 degrees requests the full ceiling, before damping is added.
The source firmware ceiling is now 75% PWM (previous flashed version: 30%).
Flashing this revision increases the same host demand by 2.5 times; it requires
fresh hardware commissioning, especially following the observed release oscillation.
The spring softens within 15 degrees
of center, with a continuous half-degree neutral region. Stronger velocity damping
and a 19 ms velocity filter reduce release overshoot. Hardware stability still
requires testing. `ffb_check.py` prints signed PWM alongside steering angle.
It does not use measured tire self-aligning torque, collision effects, road texture,
USB PID or DirectInput FFB.
The endpoint accepts signed demands and can later accept a different force model.
The firmware travel envelope is +/-450 degrees (900 degrees total), capped at 75% PWM in source.
Crossing that angle, a sensor fault, missing commands or a loop stall stops motor
output and requires F to rearm near center. Disarm driving first after a fault,
check the mechanism, center the wheel, press Enter then F. Keep the external power
cutoff reachable. Firmware timing and polarity still need physical verification.

Serial faults brake and disarm driving; stalled CARLA calls are independently
covered by the firmware command timeout. Output is off at startup, while driving
is disarmed, during preview, and at cleanup. Close the feedback client before
using the calibration dashboard. Existing joystick-only runs do not open serial.
