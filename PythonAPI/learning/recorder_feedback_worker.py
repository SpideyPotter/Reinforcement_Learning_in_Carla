"""Isolated serial owner: no pygame, CARLA calls, or image processing."""
import json
import math
from pathlib import Path
import queue
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'carla_controller'))
from ffb import Feedback, FeedbackArmRejected
from tuning import load_settings


class FeedbackLoop:
    def __init__(self, factory):
        self.factory = factory
        self.transport = factory()
        self.error = ''
        self.warning = ''
        self.follow_target = None
        self.follow_time = None

    def step(self, now, active, speed, heartbeat, warning='', toggle=False, target_degrees=None):
        healthy = active and now - heartbeat < .6 and not warning
        if toggle and self.error:
            self.transport.close()
            self.transport = self.factory()
            self.error = ''
        if self.error:
            return
        try:
            if not healthy:
                if self.transport.enabled:
                    self.transport.off()
                self.follow_target = None
                self.follow_time = None
            elif toggle:
                self.warning = ''
                if self.transport.enabled:
                    self.transport.off()
                else:
                    self.transport.arm()
            if healthy:
                if target_degrees is None:
                    self.transport.update(speed)
                elif self.transport.enabled:
                    if not math.isfinite(target_degrees) or abs(target_degrees) > 400:
                        raise ValueError('Invalid wheel follow target')
                    if self.follow_target is None:
                        self.follow_target = self.transport.angle
                        self.follow_time = now
                    delta = 90. * max(0., min(.04, now - self.follow_time))
                    self.follow_target += max(-delta, min(delta, target_degrees - self.follow_target))
                    self.follow_time = now
                    self.transport.update(speed, target_degrees=self.follow_target)
            if not self.transport.enabled and now - self.transport.last_telemetry >= .2:
                self.transport.exchange('ffb status')
        except FeedbackArmRejected as exc:
            # A rejected arm never applied force and must not freeze the recorder.
            self.warning = str(exc)
            self.transport.enabled = False
        except Exception as exc:
            self.warning = ''
            self.error = str(exc)
            print('FFB fault: ' + self.error, file=sys.stderr, flush=True)
            # Latch the fault. Do not consume late replies or auto-rearm.
            try:
                self.transport.close()
            except Exception:
                pass
            self.transport.enabled = False

    def close(self):
        self.transport.close()


def run():
    config = json.loads(sys.argv[1])
    messages = queue.SimpleQueue()
    def receive():
        try:
            for line in sys.stdin:
                messages.put(json.loads(line))
        finally:
            messages.put({'close': True})
    threading.Thread(target=receive, daemon=True).start()
    loop = None
    def publish(ready=True):
        print(json.dumps(dict(ready=ready, enabled=bool(loop and loop.transport.enabled),
                              error=loop.error if loop else '', warning=loop.warning if loop else '',
                              angle=getattr(loop.transport, 'angle', None) if loop else None)), flush=True)
    try:
        loop = FeedbackLoop(lambda: Feedback(config['vid'], config['pid'], config.get('port'), settings=load_settings()))
        publish()
        active, speed, heartbeat, warning = False, 0., 0., ''
        target_degrees = None
        previous_status = None
        last_status = 0.
        while True:
            started = time.monotonic()
            toggle = False
            while not messages.empty():
                message = messages.get_nowait()
                if message.get('close'):
                    return
                active, speed = message['active'], message['speed']
                heartbeat, warning = message['heartbeat'], message['warning']
                target_degrees = message.get('target_degrees')
                toggle = toggle or message['toggle']
            loop.step(started, active, speed, heartbeat, warning, toggle, target_degrees)
            status = (loop.transport.enabled, loop.error, loop.warning)
            if status != previous_status or started - last_status >= .2:
                publish()
                previous_status, last_status = status, started
            time.sleep(max(0., .02 - (time.monotonic() - started)))
    except Exception as exc:
        print(json.dumps(dict(ready=True, enabled=False, error=str(exc))), flush=True)
    finally:
        if loop:
            loop.close()


if __name__ == '__main__':
    run()
