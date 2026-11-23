"""50 Hz FFB in a separate process, isolated from camera/UI Python execution."""
import json
import logging
from pathlib import Path
import subprocess
import sys
import threading
import time


class RecorderFeedback:
    def __init__(self, config, watchdog, port=None):
        self.watchdog, self.report_timeout = watchdog, config['report_timeout']
        self.enabled = False
        self.error = ''
        self.warning = ''
        self.angle = None
        self.ready = threading.Event()
        self.closing = False
        self.process = subprocess.Popen(
            [sys.executable, '-u', str(Path(__file__).with_name('recorder_feedback_worker.py')),
             json.dumps(dict(vid=config['vid'], pid=config['pid'], port=port))],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0)
        self.reader = threading.Thread(target=self._receive, daemon=True)
        self.reader.start()
        if not self.ready.wait(8) or self.error:
            error = self.error or 'FFB process startup timed out'
            self.close()
            raise RuntimeError(error)
        print(f'FFB serial process ready: PID {self.process.pid}; 50 Hz; motor OFF.', flush=True)

    def _receive(self):
        try:
            for line in self.process.stdout:
                status = json.loads(line)
                previous_warning = self.warning
                self.warning, self.angle = status.get('warning', ''), status.get('angle')
                if self.warning and self.warning != previous_warning:
                    logging.getLogger('learning.recorder').warning('FFB arm rejected (recording continues): %s', self.warning)
                previous_error = self.error
                self.enabled, self.error = status['enabled'], status['error']
                if self.error and self.error != previous_error:
                    logging.getLogger('learning.recorder').error('FFB link: %s', self.error)
                elif previous_error and not self.error:
                    logging.getLogger('learning.recorder').info('FFB link reconnected; motor remains off until explicit arming')
                if status.get('ready'):
                    self.ready.set()
        except Exception as exc:
            self.error = 'FFB status link failed: ' + str(exc)
        finally:
            self.enabled = False
            if not self.closing:
                self.error = self.error or 'FFB process stopped; restart recorder'
            self.ready.set()

    def refresh(self, active, speed, toggle=False, target_degrees=None):
        if self.process.poll() is not None:
            self.enabled = False
            self.error = self.error or 'FFB process stopped; restart recorder'
            return
        try:
            self.process.stdin.write(json.dumps(dict(active=active, speed=speed,
                toggle=toggle, target_degrees=target_degrees, heartbeat=time.monotonic(), warning=self.watchdog.warning(self.report_timeout))) + '\n')
            self.process.stdin.flush()
        except (OSError, ValueError) as exc:
            self.enabled = False
            self.error = 'FFB command link failed: ' + str(exc)

    def close(self):
        self.closing = True
        try:
            if self.process.poll() is None:
                self.process.stdin.write('{"close":true}\n')
                self.process.stdin.flush()
        except (OSError, ValueError):
            pass
        try:
            self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=2)
        self.reader.join(timeout=1)
        self.process.stdin.close()
        self.process.stdout.close()
        self.enabled = False
