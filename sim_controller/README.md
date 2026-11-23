# PRJ_IV Sim Controller firmware

A single Blue Pill (STM32F103, 128 KB flash) reads the steering wheel, accelerator and brake and
shows up over its USB port as **a joystick plus a serial console**.

| Input | Sensor | Blue Pill pins | HID axis |
|---|---|---|---|
| Steering | AS5600 magnetic encoder | SCL PB6, SDA PB7, VCC 3.3V | X |
| Accelerator | Potentiometer | wiper PA0, ends 3.3V / GND | Y |
| Brake | Load cell + HX711 | DT PB12, SCK PB13, VCC 3.3V | Z |

All three axes report 0..32767; steering center = 16384.

## Build / flash

Works the same on Windows, macOS and Linux with [PlatformIO](https://platformio.org/)
(VS Code extension or `pip install platformio`).

```bash
pio run
```

Flashing goes through the FT232 USB-serial adapter: TX → PA10, RX → PA9, GND → G.
Don't connect the adapter's VCC: the micro-USB powers the board and the sensors.

1. Set BOOT0 = 1 and press RESET.
2. Upload, giving the adapter's port. On Windows, find it in Device Manager → Ports (COM & LPT):

   ```bash
   pio run -t upload --upload-port COM5
   ```

   Leaving the port out lets PlatformIO pick one automatically, but on a laptop with Bluetooth
   COM ports it may pick the wrong one. To avoid passing the port every time, set
   `upload_port` in `platformio.ini`.
3. Set BOOT0 = 0, then unplug and replug the micro-USB so the PC sees the controller again.

If the first upload after a reset says "Failed to init device", run it again. The bootloader
sometimes misses the first attempt.

**Drivers on Windows:** none needed for the controller (HID joystick + USB serial).
The FT232 adapter gets its driver from Windows Update, or install FTDI's VCP driver.

## CARLA feedback firmware (SmartElex 15S)

PA7 = PWM (TIM3 CH2, 20 kHz), PB0 = DIR, common signal ground. Fit an
external 10 kOhm PWM-to-ground pull-down. Power the driver separately; never
connect motor supply voltage to the Blue Pill. Keep motor supply off during
flashing. Retain an accessible hardware motor-power cutoff and current limiting.

This is a USB serial force endpoint alongside the existing HID joystick. It is
not a USB PID / DirectInput force-feedback device for arbitrary racing games.
The CARLA sender is in `../carla_controller/ffb.py`; see that project's README.
Commands (one terminal/client at a time):

- `ffb status`: protocol version, armed flag, fault, angle and signed PWM percent.
- `ffb arm`: arm at zero output; wheel must be within 5 degrees of saved center
  with healthy steering, brake and connected USB serial. Arming is never saved.
- `ffb force -1000`: full left demand. `1000` is full right; `0` is zero demand.
  Demand scales linearly to a maximum 75% PWM. Refresh faster than 100 ms.
- `ffb off`: immediately disarm. Calibration and other console commands also
  disarm. Old `motor` bench-pulse commands have been removed.

An independent 1 ms TIM2 interrupt stops output if host commands are absent for
100 ms or the sensor loop has not completed for 10 ms. Rearming is required after
any trip. Output increases at at most 0.1 PWM percentage point per nominal loop.
Reductions take effect immediately. A reversal removes drive immediately and
waits one loop at zero before ramping up in the new direction. The travel limit disarms at +/-450
wheel degrees; this is a shutdown envelope, not a force-producing end stop.
Weak, strong or missing magnets, I2C read errors, USB loss and brake faults stop
output. Magnet status is checked every 100 ms, so detection is not instantaneous.
These software protections require a functioning MCU and interrupts; mechanical
restraint and a physical power cutoff remain necessary. A loose magnet can give
plausible readings and cannot always be detected in software.

Positive demand means right, accounting for the bench-observed motor polarity
(DIR HIGH = left). Recheck polarity after any motor wiring, sensor orientation,
ratio or steering inversion change. The saved input Settings format is unchanged.
PWM is voltage drive, not measured motor torque: there is no current sensor or
calibrated torque regulation. No automatic minimum-duty jump is applied, because
it could make small forces abruptly move the wheel.

Build with `pio run`. The new firmware and host path still require hardware
commissioning; compiling does not verify physical direction, cutoff or damping.

## Live dashboard

```bash
pip install pyserial
python tools/monitor.py
```

Then open http://localhost:8765. It finds the controller by its USB ID (1EAF:0032), or you can
pass the port: `python tools/monitor.py COM7`. It shows live bars, raw-value graphs and
fault badges, and has a console box for calibration commands. Close other serial monitors first.

## Calibration (USB serial console)

Use the dashboard's console box, or open the controller's serial port in any terminal
(any baud rate, e.g. `pio device monitor --port COM7`) and type `help`.

1. `stream on` to watch live values (`stream off` to stop).
2. Accelerator: release it and run `cal accel_rest`, then floor it and run `cal accel_press`.
3. Brake: with your foot off, run `tare`. Then press as hard as you want 100% to be and run `cal brake_max`.
   Optional: `set brake_gamma 1.5` gives a softer start.
4. Steering: hold the wheel straight and run `center`. Then set `set range 900` (lock-to-lock degrees),
   `set ratio <sensor turns per wheel turn>` if the magnet isn't on the wheel shaft, and
   `set invert 1` if left/right are swapped.
5. `save` writes everything to flash. Run `status` to review it.

## Behaviour

- **Boot:** the brake auto-tares, so keep your foot off it while plugging in. The wheel must be
  within ±180° (at the sensor) of the saved center at power-up, because the AS5600 is single-turn
  and the firmware counts turns from that point.
- **Faults:** if the AS5600 stops responding or loses its magnet, steering goes to center. If the
  HX711 stops sending data, the brake goes to 0. The LED blinks fast while any fault is active,
  and slowly (heartbeat) when everything is OK.
- **Watchdog:** the MCU resets if the loop stalls for about 4 s (e.g. an I2C lockup).
- **Rates:** 1 kHz loop and HID reports. The brake only updates as fast as the HX711 converts
  (10 SPS by default; tie its RATE pin high for 80 SPS, which is recommended).
- **Settings** live in the last 1 KB flash page (0x0801FC00). The build is capped at 127 KB so it
  can't overwrite them.

## Source layout

| File | Purpose |
|---|---|
| `include/config.h` | pins, timing, factory-default calibration |
| `src/main.cpp` | setup, 1 kHz loop, LED, watchdog |
| `src/inputs.*` | Accelerator / Brake / Steering processing |
| `src/as5600.*`, `src/hx711.*` | sensor drivers |
| `src/hid_report.*` | custom 16-bit joystick HID descriptor |
| `src/console.*` | serial calibration commands |
| `src/settings.*` | flash-backed settings with CRC |
| `tools/monitor.py` | live dashboard (browser) for testing and calibration |
