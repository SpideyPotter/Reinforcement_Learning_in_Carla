import tempfile
import unittest
from pathlib import Path

import numpy as np

from learning.core import dump
from learning.human_record import HumanEpisode, accepted_scenarios, select_plan
from learning.state_env import FEATURES
from learning.state_workflow import load_demonstrations


class HumanRecordingTests(unittest.TestCase):
    def test_keep_requires_successful_unflagged_recording(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = {'sha256': 'hash'}
            scenario = {'id': 'human-train', 'split': 'train', 'kind': 'ordinary', 'seed': 1}
            episode = HumanEpisode(directory, manifest, scenario, np.zeros(27), 100, 'PS4')
            info = dict(frame=102, speed_mps=1, lateral_m=0, junction=False, steer=.2,
                        outcome='running', completion=.01, elapsed_s=.1, collision=False,
                        red_violation=False, signal_encounters=0, distance_m=.1, speed_cap_mps=5)
            episode.append([.2, -.5], np.ones(27) * .1, 0, False, False, info, (.8, .5))
            episode.finish('aborted')
            with self.assertRaises(ValueError):
                episode.accept()
            self.assertEqual(accepted_scenarios(directory, manifest), set())
            episode.data.update(outcome='success', flagged=True)
            with self.assertRaises(ValueError):
                episode.accept()
            episode.data['flagged'] = False
            episode.accept()
            self.assertEqual(accepted_scenarios(directory, manifest), {'human-train'})
            self.assertEqual(episode.data['source'], 'human_ps4')
            np.testing.assert_array_equal(episode.data['transitions'][0]['observation'], np.zeros(27))
            self.assertEqual(episode.data['transitions'][0]['action'], [.2, -.5])

    def test_timing_gap_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            episode = HumanEpisode(directory, {'sha256': 'hash'}, {'id': 's'}, np.zeros(27), 100, 'PS4')
            with self.assertRaises(ValueError):
                episode.append([0, 1], np.zeros(27), 0, False, False, {'frame': 103}, (1, 0))
            episode.finish('invalid')

    def test_human_only_training_rejects_expert_data(self):
        scenarios = [dict(id=s, split=s) for s in ['train', 'validation']]
        manifest = {'sha256': 'hash', 'scenarios': scenarios}
        with tempfile.TemporaryDirectory() as directory:
            for scenario in scenarios:
                dump(Path(directory) / (scenario['id'] + '-transitions.json'),
                     dict(source='builtin_expert', manifest_sha256='hash', features=FEATURES,
                          scenario=scenario, accepted=True, outcome='success', transitions=[]))
            with self.assertRaisesRegex(ValueError, 'Expected only human_ps4'):
                load_demonstrations(directory, manifest, required_source='human_ps4')

    def test_pilot_includes_validation_and_protects_holdout(self):
        manifest = {'scenarios': [dict(id='route-00-0', split='train'), dict(id='route-03-0', split='train'),
                                  dict(id='route-08-0', split='validation'), dict(id='route-10-0', split='evaluation')]}
        self.assertEqual([s['split'] for s in select_plan(manifest)], ['train', 'train', 'validation'])
        with self.assertRaises(ValueError):
            select_plan(manifest, scenario_id='route-10-0')


if __name__ == '__main__':
    unittest.main()
