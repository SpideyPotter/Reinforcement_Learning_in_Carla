import unittest
from learning.signal_timing import signal_phase


class SignalTimingTests(unittest.TestCase):
    def test_schedule_matches_original_benchmark(self):
        for count in (1, 2, 3, 4):
            for offset in (0, 17, 34):
                for forced in (False, True):
                    for tick in range(0, 4000, 7):
                        seconds = tick * .05
                        phase = seconds + offset
                        for index in range(count):
                            old = 'red'
                            if int(phase // 25) % count == index:
                                old = 'green' if phase % 25 < 20 else ('yellow' if phase % 25 < 23 else 'red')
                            if forced and seconds < 20:
                                old = 'red'
                            state, wait = signal_phase(seconds, offset, index, count, forced)
                            self.assertEqual(state, old)
                            self.assertGreaterEqual(wait, 0)

    def test_first_right_turn_countdown(self):
        self.assertEqual(signal_phase(24, 0, 1, 3), ('red', 1))
        self.assertEqual(signal_phase(25, 0, 1, 3), ('green', 20))
        self.assertEqual(signal_phase(45, 0, 1, 3), ('yellow', 55))
        self.assertEqual(signal_phase(50, 0, 1, 3), ('red', 50))
        self.assertEqual(signal_phase(0, 0, 0, 3, True), ('red', 75))
