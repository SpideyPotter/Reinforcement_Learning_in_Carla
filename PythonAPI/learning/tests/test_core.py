import tempfile
import unittest
from pathlib import Path

import numpy as np

from learning.core import (DT, EpisodeRules, RouteTracker, action_from_pedals,
                           crosses_stop_line, digest, dump, read_manifest, scenarios)
from learning.metrics import aggregate, summarize_episode, wilson


def state(**changes):
    value = dict(inside=True, collision=False, red_violation=False, blocked=False,
                 speed_mps=2, speed_cap_mps=7, completion=0, gained_m=.2, goal_distance_m=50)
    value.update(changes)
    return value


class CoreTests(unittest.TestCase):
    def test_route_cannot_reward_reverse_repeat_or_shortcut(self):
        route = RouteTracker([[x, 0, 0] for x in range(0, 21, 2)])
        self.assertEqual(route.update(np.array([1, 0, 0]), 5, 1.75)['gained_m'], 1)
        self.assertEqual(route.update(np.array([0, 0, 0]), 5, 1.75)['gained_m'], 0)
        self.assertEqual(route.update(np.array([1, 0, 0]), 5, 1.75)['gained_m'], 0)
        self.assertEqual(route.update(np.array([10, 0, 0]), 5, 1.75)['gained_m'], 0)
        self.assertEqual(route.update(np.array([2, 4, 0]), 5, 1.75)['gained_m'], 0)
        self.assertEqual(route.update(np.array([2, 0, 0]), 5, 1.75)['gained_m'], 1)

    def test_stop_line_crossing_requires_direction_and_lane(self):
        args = ([0, 0], [1, 0], 1.75)
        self.assertTrue(crosses_stop_line([-1, 0], [1, 0], *args))
        self.assertFalse(crosses_stop_line([1, 0], [-1, 0], *args))
        self.assertFalse(crosses_stop_line([-1, 5], [1, 5], *args))
        self.assertFalse(crosses_stop_line([-1, 0], [-.1, 0], *args))

    def test_tracking_recovers_after_brief_corner_excursion(self):
        route = RouteTracker([[x, 0, 0] for x in range(20)])
        route.update(np.array([1., 0, 0]), 10, .5)
        route.update(np.array([2., .6, 0]), 10, .5)
        route.update(np.array([3., .6, 0]), 10, .5)
        recovered = route.update(np.array([4., .3, 0]), 10, .5)
        self.assertEqual(recovered['progress_m'], 4)
        self.assertLessEqual(recovered['gained_m'], 1.75)

    def test_terminal_vs_truncation_and_success_requires_stop(self):
        rules = EpisodeRules(max_seconds=.1)
        _, terminated, truncated, reason = rules.step(state(), 0)
        self.assertEqual((terminated, truncated, reason), (False, True, 'timeout'))
        rules = EpisodeRules()
        self.assertEqual(rules.step(state(completion=1, goal_distance_m=1, speed_mps=2), 0)[3], '')
        self.assertEqual(rules.step(state(completion=1, goal_distance_m=1, speed_mps=.5), 0)[1:], (True, False, 'success'))
        self.assertEqual(EpisodeRules().step(state(collision=True), 0)[1:], (True, False, 'collision'))

    def test_legitimate_wait_is_not_stuck(self):
        rules = EpisodeRules()
        for _ in range(400):
            self.assertEqual(rules.step(state(speed_mps=0, blocked=True), 0)[3], '')
        for _ in range(299):
            rules.step(state(speed_mps=0), 0)
        self.assertEqual(rules.step(state(speed_mps=0), 0)[3], 'stuck')

    def test_offroad_grace_and_collision_priority(self):
        rules = EpisodeRules()
        for _ in range(10):
            self.assertEqual(rules.step(state(inside=False), 0)[3], '')
        self.assertEqual(rules.step(state(inside=False), 0)[3], 'offroad')
        self.assertEqual(EpisodeRules().step(state(collision=True, completion=1, speed_mps=0, goal_distance_m=0), 0)[3], 'collision')

    def test_seed_pools_are_disjoint_and_balanced(self):
        pools = scenarios()
        self.assertEqual(len({s['seed'] for s in pools}), len(pools))
        self.assertEqual(len({s['id'] for s in pools}), len(pools))
        evaluation = [s for s in pools if s['split'] == 'evaluation']
        for kind in ('ordinary', 'slow_lead', 'red_light'):
            self.assertEqual(sum(s['kind'] == kind for s in evaluation), 10)

    def test_brake_precedence(self):
        np.testing.assert_allclose(action_from_pedals(2, .8, .5), [1, -.5])

    def test_manifest_tamper_detection(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / 'manifest.json'
            value = {'x': 1}
            value['sha256'] = digest(value)
            dump(p, value)
            self.assertEqual(read_manifest(p)['x'], 1)
            value['x'] = 2
            dump(p, value)
            with self.assertRaises(ValueError):
                read_manifest(p)

    def test_confidence_interval_nonzero_width(self):
        low, high = wilson(30, 30)
        self.assertLess(low, 1)
        self.assertAlmostEqual(high, 1)


if __name__ == '__main__':
    unittest.main()
