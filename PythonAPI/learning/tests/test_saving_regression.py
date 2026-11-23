import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from learning.core import dump
from learning.human_record import HumanEpisode
from learning.parking import parking_valid


class SavingRegressionTests(unittest.TestCase):
    def test_numpy_scalar_telemetry_saves_without_losing_native_types(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'telemetry.json'
            dump(path, {'valid':np.bool_(True),'frame':np.int64(123),'speed':np.float32(1.5)})
            data=json.loads(path.read_text())
            self.assertIs(data['valid'], True)
            self.assertEqual(data['frame'],123)
            self.assertEqual(data['speed'],1.5)
            self.assertFalse(path.with_suffix('.json.tmp').exists())
        self.assertIs(type(parking_valid((0,0,0),0,(2,1),dict(center=[0,0,0],yaw=0,width_m=3,length_m=6))),bool)

    def test_saved_success_can_be_reviewed_and_kept_after_crash(self):
        with tempfile.TemporaryDirectory() as directory:
            scenario={'id':'route-00-0','split':'train'}
            path=Path(directory)/'route-00-0-20261121-transitions.json'
            dump(path,dict(outcome='success',accepted=False,flagged=False,manifest_sha256='hash',
                           source='human_sim',scenario=scenario,transitions=[{'frame':1,'next_frame':3}]))
            episode=HumanEpisode.pending_success(directory,{'sha256':'hash'},scenario)
            self.assertIsNotNone(episode)
            episode.accept()
            self.assertTrue(json.loads(path.read_text())['accepted'])
            self.assertIsNone(HumanEpisode.pending_success(directory,{'sha256':'hash'},scenario))
