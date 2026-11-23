import unittest
from learning.parking import parking_valid
from learning.core import EpisodeRules


class ParkingTests(unittest.TestCase):
    goal = dict(center=[175,205,0],yaw=-90,width_m=3.5,length_m=7)
    def test_whole_car_must_fit_and_align(self):
        self.assertTrue(parking_valid((175,205,0),-90,(2.4,1.1),self.goal))
        self.assertFalse(parking_valid((176,205,0),-90,(2.4,1.1),self.goal))
        self.assertFalse(parking_valid((175,205,0),0,(2.4,1.1),self.goal))
        self.assertFalse(parking_valid((175,207,0),-90,(2.4,1.1),self.goal))

    def test_parking_requires_two_seconds_stopped_and_hold_resets(self):
        state=dict(inside=True,collision=False,red_violation=False,blocked=False,
                   speed_mps=0,speed_cap_mps=7,completion=1,gained_m=0,goal_distance_m=.3,
                   parking_valid=True,required_completion=.95,goal_tolerance_m=2,
                   arrival_speed_mps=.15,arrival_hold_s=2)
        rules=EpisodeRules()
        for _ in range(19):self.assertEqual(rules.step(state,0)[3],'')
        state['parking_valid']=False
        self.assertEqual(rules.step(state,0)[3],'')
        self.assertEqual(rules.arrival_hold,0)
        state['parking_valid']=True
        for _ in range(19):self.assertEqual(rules.step(state,0)[3],'')
        self.assertEqual(rules.step(state,0)[3],'success')
        self.assertEqual(EpisodeRules().step(dict(state,collision=True),0)[3],'collision')
