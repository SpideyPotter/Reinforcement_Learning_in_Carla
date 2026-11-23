import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
os.environ.setdefault('SDL_AUDIODRIVER', 'dummy')
import pygame

from dashboard import Dashboard
from ffb import Feedback, modeled_force
from test_ffb import FakeSerial
from tuning import ForceSettings, load_settings, save_settings


class TuningTests(unittest.TestCase):
    def test_defaults_match_previous_tuning_and_strength_caps_output(self):
        for angle in (-450, -40, -5, 0, 5, 40, 450):
            for velocity in (-200, 0, 200):
                original = modeled_force(angle, velocity, 30)
                self.assertAlmostEqual(modeled_force(angle, velocity, 30, ForceSettings()), original)
                reduced = modeled_force(angle, velocity, 30, ForceSettings(strength=0.25))
                self.assertAlmostEqual(reduced, original * 0.25)
                self.assertLessEqual(abs(reduced), 0.25)
                self.assertEqual(modeled_force(angle, velocity, 30, ForceSettings(strength=0)), 0)

    def test_validation_and_save_reload(self):
        for key, value in [('strength', 1.01), ('strength', True), ('damping', -1),
                           ('centering', float('nan')), ('speed_effect', float('inf')),
                           ('neutral_degrees', 6)]:
            with self.assertRaises(ValueError):
                ForceSettings(**{key: value})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'settings.json'
            self.assertEqual(load_settings(path), ForceSettings())
            settings = ForceSettings(strength=0.42, damping=1.8)
            save_settings(settings, path)
            self.assertEqual(load_settings(path), settings)
            self.assertFalse(path.with_name(path.name + '.tmp').exists())
            path.write_text(json.dumps({'version': 20, 'settings': {}}))
            with self.assertRaises(ValueError):
                load_settings(path)

    def test_live_strength_zero_is_immediate_without_rearming(self):
        fake = FakeSerial()
        with patch('ffb.serial.Serial', return_value=fake), patch('ffb.time.sleep'):
            feedback = Feedback(1, 2, 'TEST')
            try:
                feedback.arm()
                feedback.angle = 35
                feedback.previous_angle = 35
                feedback.previous_time -= 0.02
                feedback.settings = ForceSettings(strength=0)
                feedback.update(0)
                self.assertEqual(fake.commands[-1], b'ffb force 0\n')
                self.assertTrue(feedback.enabled)
            finally:
                feedback.close()

    def test_force_increases_blend_instead_of_jumping(self):
        fake = FakeSerial()
        with patch('ffb.serial.Serial', return_value=fake), patch('ffb.time.sleep'):
            feedback = Feedback(1, 2, 'TEST', settings=ForceSettings(strength=0.1))
            try:
                feedback.arm()
                feedback.angle = feedback.previous_angle = 40
                feedback.previous_time -= 0.02
                feedback.settings = ForceSettings(strength=1)
                feedback.update(0)
                force = int(fake.commands[-1].decode().split()[-1])
                self.assertGreater(abs(force), 100)
                self.assertLess(abs(force), 500)
                self.assertEqual(sum(b'ffb arm' in command for command in fake.commands), 1)
            finally:
                feedback.close()


class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pygame.init()

    @classmethod
    def tearDownClass(cls):
        pygame.quit()

    def test_slider_clamp_keyboard_reset_and_off(self):
        panel = Dashboard()
        try:
            track = panel.track(0)
            panel.handle([pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=track.midleft)])
            self.assertEqual(panel.settings.strength, 0)
            panel.handle([pygame.event.Event(pygame.MOUSEMOTION, pos=(9999, track.y), buttons=(1, 0, 0))])
            self.assertEqual(panel.settings.strength, 1)
            panel.handle([pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=track.midright)])
            panel.handle([pygame.event.Event(pygame.KEYDOWN, key=pygame.K_LEFT, mod=0)])
            self.assertEqual(panel.settings.strength, 0.99)
            self.assertTrue(panel.handle([pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=panel.off_button.center)]))
            panel.handle([pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=panel.reset_button.center)])
            self.assertEqual(panel.settings, ForceSettings())
        finally:
            panel.close()

    def test_background_save_and_unsaved_edit_after_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'tuning.json'
            panel = Dashboard(path=path)
            try:
                panel.settings = ForceSettings(strength=0.4)
                panel.handle([pygame.event.Event(pygame.KEYDOWN, key=pygame.K_s, mod=pygame.KMOD_CTRL)])
                panel.settings = ForceSettings(strength=0.6)
                panel.saving.result(timeout=2)
                panel.poll_save()
                self.assertEqual(load_settings(path).strength, 0.4)
                self.assertNotEqual(panel.saved, panel.settings)
            finally:
                panel.close()

    def test_saving_failure_reports_error_and_keeps_controls_usable(self):
        panel = Dashboard()
        try:
            with patch('dashboard.save_settings', side_effect=OSError('disk unavailable')):
                panel._save()
                with self.assertRaises(OSError):
                    panel.saving.result(timeout=2)
                panel.poll_save()
                self.assertIn('Save failed', panel.message)
            self.assertTrue(panel.handle([pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=panel.off_button.center)]))
        finally:
            panel.close()


if __name__ == '__main__':
    unittest.main()
