import unittest
from learning.score_sac_destination import score


def rows():
    return [dict(inside=True,collision=False,red_violation=False,completion=.998,goal_distance_m=1.8,
                 speed_mps=.05,speed_cap_mps=6.94,elapsed_s=(i+1)*.1,outcome='stuck' if i==24 else '') for i in range(25)]


class DestinationScoreTests(unittest.TestCase):
    def test_arrival_waives_parking_only_and_requires_complete_hold(self):
        self.assertTrue(score(rows())['success'])
        self.assertFalse(score(rows()[:19])['success'])
        distant=rows()
        for row in distant:row['goal_distance_m']=3.
        self.assertFalse(score(distant)['success'])

    def test_safety_failures_are_not_waived(self):
        for field in ('collision','red_violation'):
            r=rows();r[0][field]=True;self.assertFalse(score(r)['success'])
        r=rows()
        for row in r:row['inside']=False
        self.assertFalse(score(r)['success'])
