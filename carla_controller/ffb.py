"""USB serial force transport and modeled centering/damping, not measured tire torque."""
import math
import time

import serial
from serial.tools import list_ports
from tuning import ForceSettings


def modeled_force(angle, velocity, speed_kmh, settings=None):
    """Signed normalized force: positive turns right. No minimum-duty jump."""
    if not all(math.isfinite(v) for v in (angle, velocity, speed_kmh)):
        raise ValueError('Invalid feedback input')
    settings = settings or ForceSettings()
    # Demand is normalized; the flashed firmware determines the PWM ceiling.
    # Reduce spring stiffness near center to avoid snapping across zero.
    # A continuous half-degree neutral region avoids reacting to sensor noise.
    displacement = math.copysign(max(0., abs(angle) - settings.neutral_degrees), angle)
    stiffness = settings.centering * (0.040 + 0.010 * settings.speed_effect * min(abs(speed_kmh) / 60, 1))
    center_blend = 0.45 + 0.55 * min(abs(displacement) / 15, 1)
    spring = -displacement * stiffness * center_blend
    force = spring - velocity * 0.012 * settings.damping
    return settings.strength * max(-1., min(1., force))


class FeedbackArmRejected(RuntimeError):
    """Firmware safely refused arming; the serial link is still healthy."""


class Feedback:
    def __init__(self, vid, pid, port=None, settings=None):
        if port is None:
            matches = [p.device for p in list_ports.comports() if p.vid == vid and p.pid == pid]
            if len(matches) != 1:
                raise RuntimeError(f'Expected one feedback COM port, found {matches}')
            port = matches[0]
        self.port = serial.Serial(port, 115200, timeout=0.005, write_timeout=0.03)
        self.port.dtr = True
        self.enabled = False
        self.angle = 0.
        self.previous_angle = None
        self.previous_time = None
        self.velocity = 0.
        self.fault = 'disarmed'
        self.pwm = 0.
        self.settings = settings or ForceSettings()
        self.effective_settings = self.settings
        self.last_telemetry = 0.
        self.pending = bytearray()
        try:
            time.sleep(0.1)
            self.port.reset_input_buffer()
            self.exchange('ffb off')
        except BaseException:
            self.close()
            raise

    def exchange(self, command):
        self.port.write((command + '\n').encode('ascii'))
        deadline = time.monotonic() + 0.06
        while time.monotonic() < deadline:
            # Read available bytes immediately instead of waiting to fill 256 bytes.
            data = self.port.read(max(1, self.port.in_waiting))
            self.pending.extend(data)
            if len(self.pending) > 2048:
                raise RuntimeError('Feedback serial response too long')
            while b'\n' in self.pending:
                line, _, rest = self.pending.partition(b'\n')
                self.pending = bytearray(rest)
                line = line.decode('ascii', errors='replace').strip()
                if not line.startswith('FFB '):
                    continue
                fields = dict(word.split('=', 1) for word in line.split()[1:])
                if fields.get('v') != '1' or fields.get('armed') not in ('0', '1'):
                    raise RuntimeError('Unsupported feedback firmware')
                angle = float(fields['angle'])
                if not math.isfinite(angle):
                    raise RuntimeError('Invalid steering telemetry')
                self.enabled = fields['armed'] == '1'
                self.fault = fields['fault']
                self.angle = angle
                self.pwm = float(fields['pwm'])
                if not math.isfinite(self.pwm) or abs(self.pwm) > 100:
                    raise RuntimeError('Invalid PWM telemetry')
                self.last_telemetry = time.monotonic()
                return
        raise RuntimeError('FFB serial response timed out; feedback stopped. Press F to reconnect.')

    def arm(self):
        self.exchange('ffb arm')
        self.previous_angle = self.angle
        self.previous_time = time.monotonic()
        self.velocity = 0.
        self.effective_settings = self.settings
        if not self.enabled:
            raise FeedbackArmRejected(f'OFF: {self.fault}; angle {self.angle:.1f} deg. Center within 5 deg/check sensors; F retries.')

    def update(self, speed_kmh, target_degrees=None):
        if not self.enabled:
            return
        now = time.monotonic()
        dt = now - self.previous_time
        if dt < 0 or dt > 0.08:
            self.off()
            raise RuntimeError('Feedback frame stalled; press F to rearm')
        if dt < 0.001:
            self.exchange('ffb force 0')
            return
        measured = (self.angle - self.previous_angle) / dt
        # ~19 ms filter time constant, versus ~56 ms in the previous tuning.
        # Respond to deceleration sooner to reduce overshoot on release.
        alpha = 1 - math.exp(-dt / 0.019)
        self.velocity += alpha * (measured - self.velocity)
        self.previous_angle = self.angle
        self.previous_time = now
        self.effective_settings = self.effective_settings.blend(self.settings, 1 - math.exp(-dt / 0.2))
        if target_degrees is None:
            force = modeled_force(self.angle, self.velocity, speed_kmh, self.effective_settings)
        else:
            if not math.isfinite(target_degrees) or abs(target_degrees) > 400:
                raise ValueError('Wheel follow target outside safe range')
            # Physical wheel servo only: never controls the CARLA vehicle.
            error = target_degrees - self.angle
            force = max(-.25, min(.25, .012 * error - .006 * self.velocity))
        # A reduced strength limit takes effect immediately, including zero.
        force = max(-self.settings.strength, min(self.settings.strength, force))
        self.exchange(f'ffb force {round(force * 1000)}')
        if not self.enabled:
            raise RuntimeError('Feedback disarmed: ' + self.fault)

    def off(self):
        self.enabled = False
        self.exchange('ffb off')

    def close(self):
        self.enabled = False
        try:
            self.port.write(b'ffb off\n')
        except Exception:
            pass
        finally:
            self.port.close()
