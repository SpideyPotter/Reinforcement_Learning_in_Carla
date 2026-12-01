"""Offline checks: python -m unittest test_gamepad_workflow.py"""
import unittest
from unittest.mock import Mock, patch
from enum import Enum

import pygame
from gamepad_input import GamepadInput, GamepadSteering, stick, trigger
from build_dataset import assign_splits, split_segments
import carla
from collect_pedal_data import RouteCommander


class WorkflowTests(unittest.TestCase):
    def test_axis_ranges_and_deadzone(self):
        self.assertEqual(stick(-32768), -1)
        self.assertEqual(stick(32767), 1)
        self.assertEqual(stick(1000), 0)
        self.assertEqual(trigger(-32768), 0)
        self.assertEqual(trigger(0), 0)
        self.assertEqual(trigger(32767), 1)

    def test_disconnect_and_mapping(self):
        pad = GamepadInput.__new__(GamepadInput)
        pad.device = Mock()
        pad.device.attached.return_value = False
        self.assertEqual(pad.read(), (False, 0, 0, None))
        self.assertEqual(GamepadSteering().read(None, 0.05, None), (0, 0))
        pad.device.attached.return_value = True
        axes = {pygame.CONTROLLER_AXIS_LEFTX: -32768,
                pygame.CONTROLLER_AXIS_TRIGGERRIGHT: 32767,
                pygame.CONTROLLER_AXIS_TRIGGERLEFT: 0}
        pad.device.get_axis.side_effect = axes.__getitem__
        self.assertEqual(pad.read(), (True, 100, 0, -1))

    def test_episode_split_keeps_whole_drives_together(self):
        rows = [dict(session_id="s", episode_id=e, frame=e * 10 + f)
                for e in range(10) for f in range(3)]
        assign_splits(rows, [0.8, 0.1, 0.1], "episode", 30, 0)
        self.assertEqual(len(split_segments(rows)), 10)
        self.assertEqual({r["split"] for r in rows}, {"train", "val", "test"})
        for episode in range(10):
            self.assertEqual(len({r["split"] for r in rows if r["episode_id"] == episode}), 1)

    def test_route_success_requires_proximity_to_goal(self):
        class Options(Enum):
            LANEFOLLOW = 1
            VOID = 2
        route = RouteCommander.__new__(RouteCommander)
        waypoint = Mock()
        waypoint.transform = carla.Transform(carla.Location(x=100))
        route._route = [(waypoint, Options.LANEFOLLOW)]
        route._index = 0
        route.route_id = 1
        with patch("collect_pedal_data.RoadOption", Options):
            self.assertFalse(route.update(carla.Location(x=90))["finished"])
            self.assertTrue(route.update(carla.Location(x=98))["finished"])


if __name__ == "__main__":
    unittest.main()
