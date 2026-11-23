import unittest
from learning.rerender_drive import state_pose,signal_seconds,training_eligible


class RerenderTests(unittest.TestCase):
    def test_pre_action_pose_uses_previous_telemetry_not_current_action_result(self):
        route={'start':dict(x=1,y=2,z=.5,yaw=45)}
        telemetry=[dict(position=[3,4,.22],yaw=50),dict(position=[5,6,.22],yaw=60)]
        initial=state_pose(0,route,telemetry)
        self.assertTrue(initial['approximate_initial_pose'])
        self.assertEqual(initial['position'],[1,2,.22])
        self.assertEqual(state_pose(1,route,telemetry)['position'],[3,4,.22])
        self.assertEqual(state_pose(2,route,telemetry)['position'],[5,6,.22])

    def test_initial_unknown_pose_and_reverse_are_not_forward_training_samples(self):
        row=dict(action=[0,.2,1],observation=[0.]*29)
        self.assertFalse(training_eligible(0,row));self.assertTrue(training_eligible(1,row))
        row['action'][2]=-1;self.assertFalse(training_eligible(1,row))
        row['action'][2]=1;row['observation'][28]=1;self.assertFalse(training_eligible(1,row))

    def test_signal_phase_matches_last_physics_tick_of_recorded_observation(self):
        self.assertEqual(signal_seconds(0),0)
        self.assertAlmostEqual(signal_seconds(1),.05)
        self.assertAlmostEqual(signal_seconds(100),9.95)
