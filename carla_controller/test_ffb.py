import math
import unittest
from unittest.mock import patch
from ffb import Feedback, modeled_force


class FakeSerial:
    def __init__(self):
        self.commands = []
        self.reply = b''
        self.closed = False
        self.armed = False
        self.reject = False

    def write(self, data):
        self.commands.append(data)
        if b'arm' in data:
            self.armed = not self.reject
        if b'off' in data:
            self.armed = False
        self.reply = (f'FFB v=1 armed={int(self.armed)} fault=none angle=0 pwm=0\n').encode()

    @property
    def in_waiting(self):
        return len(self.reply)

    def read(self, count):
        # Deliberately fragment replies, as real USB serial may do.
        result, self.reply = self.reply[:7], self.reply[7:]
        return result

    def reset_input_buffer(self):
        pass

    def close(self):
        self.closed = True


class FeedbackTests(unittest.TestCase):
    def test_centering_and_damping_signs(self):
        self.assertEqual(modeled_force(0, 0, 0), 0)
        self.assertLess(modeled_force(30, 0, 0), 0)
        self.assertGreater(modeled_force(-30, 0, 0), 0)
        self.assertLess(modeled_force(0, 100, 0), 0)
        self.assertGreater(modeled_force(0, -100, 0), 0)

    def test_limits_and_invalid_inputs(self):
        self.assertAlmostEqual(modeled_force(20, 0, 0), -0.78)
        self.assertEqual(modeled_force(26, 0, 0), -1)
        self.assertEqual(modeled_force(40, 0, 0), -1)
        self.assertEqual(modeled_force(10000, 10000, 100), -1)
        self.assertEqual(modeled_force(-10000, -10000, 100), 1)
        for bad in (math.nan, math.inf):
            with self.assertRaises(ValueError):
                modeled_force(bad, 0, 0)

    def test_center_noise_and_release_braking(self):
        for angle in (-0.5, -0.1, 0, 0.1, 0.5):
            self.assertEqual(modeled_force(angle, 0, 0), 0)
        self.assertLess(abs(modeled_force(1, 0, 0)), 0.01)
        # While returning quickly from the right, force should oppose motion
        # before crossing center, rather than accelerate the overshoot.
        self.assertGreater(modeled_force(10, -100, 0), 0)
        self.assertLess(modeled_force(-10, 100, 0), 0)

    def test_explicit_arming_and_cleanup(self):
        fake = FakeSerial()
        with patch('ffb.serial.Serial', return_value=fake), patch('ffb.time.sleep'):
            f = Feedback(1, 2, 'COM_TEST')
            self.assertFalse(f.enabled)
            f.update(20)
            self.assertEqual(fake.commands, [b'ffb off\n'])
            f.arm()
            self.assertTrue(f.enabled)
            f.previous_time -= 0.02
            f.update(20)
            self.assertIn(b'ffb force 0\n', fake.commands)
            f.close()
            self.assertEqual(fake.commands[-1], b'ffb off\n')
            self.assertTrue(fake.closed)

    def test_rejected_arm_does_not_send_force(self):
        fake = FakeSerial()
        with patch('ffb.serial.Serial', return_value=fake), patch('ffb.time.sleep'):
            f = Feedback(1, 2, 'COM_TEST')
            fake.reject = True
            with self.assertRaises(RuntimeError):
                f.arm()
            f.update(20)
            self.assertFalse(any(b'force' in c for c in fake.commands))
            f.close()

    def test_frame_stall_disarms_without_refresh(self):
        fake = FakeSerial()
        with patch('ffb.serial.Serial', return_value=fake), patch('ffb.time.sleep'):
            f = Feedback(1, 2, 'COM_TEST')
            f.arm()
            f.previous_time -= 1
            with self.assertRaises(RuntimeError):
                f.update(20)
            self.assertFalse(f.enabled)
            self.assertEqual(fake.commands[-1], b'ffb off\n')
            f.close()


if __name__ == '__main__':
    unittest.main()
