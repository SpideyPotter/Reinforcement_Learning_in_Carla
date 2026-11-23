"""Joystick mapping and USB report watchdog. Never opens the serial interface."""
import json
import math
from pathlib import Path
import threading
import time

import hid
import pygame


def load_config(path):
    config = json.loads(Path(path).read_text())
    for key in ('steering', 'throttle', 'brake'):
        if not isinstance(config[key]['axis'], int) or config[key]['axis'] < 0:
            raise ValueError(f'{key}.axis must be a nonnegative integer')
    if not 0 <= config['steering_deadzone'] < 1:
        raise ValueError('steering_deadzone must be in [0, 1)')
    if config['steering_exponent'] <= 0 or config['steering_gain'] < 0:
        raise ValueError('Invalid steering gain or exponent')
    if config['report_timeout'] <= 0 or not 0 < config['fixed_delta_seconds'] <= 0.1:
        raise ValueError('Invalid report timeout or timestep')
    return config


def discover(name, index=None):
    pygame.joystick.init()
    devices = []
    for i in range(pygame.joystick.get_count()):
        joystick = pygame.joystick.Joystick(i)
        joystick.init()
        devices.append(joystick)
        print(f'Joystick {i}: {joystick.get_name()} ({joystick.get_numaxes()} axes)', flush=True)
    if index is not None:
        if not 0 <= index < len(devices):
            raise RuntimeError(f'Joystick index {index} is unavailable')
        return devices[index]
    matches = [j for j in devices if name.lower() in j.get_name().lower()]
    if len(matches) != 1:
        raise RuntimeError(f'Expected one joystick matching {name!r}; found {len(matches)}. Use --joystick-index from the list above.')
    return matches[0]


class ReportWatchdog:
    def __init__(self, vid, pid):
        matches = [d for d in hid.enumerate(vid, pid)
                   if d.get('usage_page') == 1 and d.get('usage') in (4, 5)]
        if len(matches) != 1:
            raise RuntimeError(f'Expected one HID joystick {vid:04X}:{pid:04X}; found {len(matches)}. Check USB connection and VID/PID. Driving is disabled without a report watchdog.')
        self.device = hid.device()
        self.device.open_path(matches[0]['path'])
        self.last_report = 0.0
        self.error = ''
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        try:
            while not self.stop.is_set():
                if self.device.read(256, 100):
                    self.last_report = time.monotonic()
        except Exception as exc:
            self.error = str(exc)

    def warning(self, timeout):
        if self.error:
            return 'USB read failed: ' + self.error
        if time.monotonic() - self.last_report > timeout:
            return 'USB reports missing: FULL BRAKE'
        return ''

    def close(self):
        self.stop.set()
        self.thread.join(timeout=1)
        if not self.thread.is_alive():
            self.device.close()


def mapped(axes, config):
    values = {}
    for key in ('steering', 'throttle', 'brake'):
        value = axes[config[key]['axis']]
        if not math.isfinite(value):
            raise ValueError('Nonfinite joystick reading')
        value = max(-1.0, min(1.0, value))
        values[key] = -value if config[key]['invert'] else value
    steer = values['steering']
    dead = config['steering_deadzone']
    magnitude = max(0, (abs(steer) - dead) / (1 - dead))
    steer = math.copysign(magnitude ** config['steering_exponent'], steer)
    return (max(-1, min(1, steer * config['steering_gain'])),
            (values['throttle'] + 1) / 2, (values['brake'] + 1) / 2)
