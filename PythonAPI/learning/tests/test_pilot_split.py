import tempfile
import unittest
from pathlib import Path
from learning.core import dump
from learning.state_env import FEATURES
from learning.state_workflow import load_demonstrations


class PilotSplitTests(unittest.TestCase):
    def test_whole_route_is_reserved_and_evaluation_never_enters_training(self):
        scenarios=[dict(id='a',route_id='route-a',split='train'),
                   dict(id='b0',route_id='route-b',split='train'),
                   dict(id='b1',route_id='route-b',split='train'),
                   dict(id='test',route_id='test',split='evaluation')]
        manifest=dict(sha256='hash',scenarios=scenarios,features=FEATURES)
        with tempfile.TemporaryDirectory() as directory:
            for number,scenario in enumerate(scenarios):
                row=dict(frame=1,next_frame=3,observation=[0.]*len(FEATURES),next_observation=[0.]*len(FEATURES),
                         action=[number/10,0],terminated=True,truncated=False)
                dump(Path(directory)/(scenario['id']+'-transitions.json'),
                     dict(manifest_sha256='hash',features=FEATURES,source='human_sim',scenario=scenario,
                          accepted=True,outcome='success',transitions=[row]))
            pools=load_demonstrations(directory,manifest,'human_sim',validation_routes=('route-b',))
            self.assertEqual([r['action'][0] for r in pools['train']],[0.])
            self.assertEqual([r['action'][0] for r in pools['validation']],[.1,.2])
