import unittest
from learning.recorder_feedback_worker import FeedbackLoop, FeedbackArmRejected


class FakeTransport:
    def __init__(self):
        self.enabled = False
        self.last_telemetry = 100.
        self.updates = 0
        self.closed = False
        self.fail = False
    def arm(self): self.enabled = True
    def off(self): self.enabled = False
    def exchange(self, command): pass
    def update(self, speed):
        if self.fail: raise RuntimeError('simulated serial timeout')
        if self.enabled: self.updates += 1
    def close(self):
        self.enabled = False
        self.closed = True


class FeedbackWorkerTests(unittest.TestCase):
    def test_stale_main_loop_disarms_without_automatic_rearm(self):
        loop = FeedbackLoop(FakeTransport)
        loop.step(100, True, 10, 100, toggle=True)
        self.assertTrue(loop.transport.enabled)
        loop.step(100.7, True, 10, 100)
        self.assertFalse(loop.transport.enabled)
        loop.step(100.8, True, 10, 100.8)
        self.assertFalse(loop.transport.enabled)
        loop.step(100.9, True, 10, 100.9, toggle=True)
        self.assertTrue(loop.transport.enabled)
        loop.step(101, True, 10, 101, warning='USB reports missing')
        self.assertFalse(loop.transport.enabled)
        loop.close()

    def test_timeout_latches_and_explicit_reconnect_uses_new_transport(self):
        loop = FeedbackLoop(FakeTransport)
        old = loop.transport
        old.fail = True
        loop.step(100, True, 10, 100, toggle=True)
        self.assertTrue(old.closed)
        self.assertIn('timeout', loop.error)
        loop.step(100.1, True, 10, 100.1)
        self.assertIs(loop.transport, old)
        loop.step(100.2, False, 0, 100.2, toggle=True)
        self.assertIsNot(loop.transport, old)
        self.assertEqual(loop.error, '')
        self.assertFalse(loop.transport.enabled)
        loop.step(100.3, True, 10, 100.3)
        self.assertFalse(loop.transport.enabled)
        loop.step(100.4, True, 10, 100.4, toggle=True)
        self.assertTrue(loop.transport.enabled)
        loop.close()


class ArmRejectionTests(unittest.TestCase):
    def test_arm_rejected_warns_without_link_fault_or_reopening(self):
        class Rejected(FakeTransport):
            reject = True
            def arm(self):
                if self.reject:
                    raise FeedbackArmRejected('center_or_sensor; angle 12 deg')
                self.enabled = True
        loop = FeedbackLoop(Rejected)
        transport = loop.transport
        loop.step(100, True, 10, 100, toggle=True)
        self.assertEqual(loop.error, '')  # Recorder must continue, never pause/flag.
        self.assertIn('center_or_sensor', loop.warning)
        self.assertFalse(transport.enabled)
        self.assertFalse(transport.closed)
        loop.step(100.1, True, 10, 100.1)
        self.assertFalse(transport.enabled)  # No automatic arm retry.
        transport.reject = False
        loop.step(100.2, True, 10, 100.2, toggle=True)
        self.assertIs(loop.transport, transport)
        self.assertTrue(transport.enabled)
        self.assertEqual(loop.warning, '')
        loop.close()

class WheelFollowTests(unittest.TestCase):
    def test_target_slews_and_stale_heartbeat_disarms(self):
        class Following(FakeTransport):
            angle = 0.
            def update(self, speed, target_degrees=None):
                self.target = target_degrees
        loop = FeedbackLoop(Following)
        loop.step(100, True, 0, 100, toggle=True, target_degrees=300)
        self.assertEqual(loop.transport.target, 0.)
        loop.step(100.02, True, 0, 100.02, target_degrees=300)
        self.assertAlmostEqual(loop.transport.target, 1.8)
        loop.step(100.7, True, 0, 100.02, target_degrees=300)
        self.assertFalse(loop.transport.enabled)
        self.assertIsNone(loop.follow_target)

    def test_invalid_target_latches_fault(self):
        class Following(FakeTransport):
            angle = 0.
        loop = FeedbackLoop(Following)
        loop.step(100, True, 0, 100, toggle=True, target_degrees=float('nan'))
        self.assertIn('Invalid wheel follow target', loop.error)
        self.assertFalse(loop.transport.enabled)
