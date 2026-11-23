import unittest
import numpy as np
from learning.activities import parking_area_contains
from learning.core import RouteTracker


class ActivityRouteTests(unittest.TestCase):
    def test_reverse_retrace_advances_only_after_staging_gate(self):
        tracker=RouteTracker([[0,0,0],[1,0,0],[2,0,0],[3,0,0],[4,0,0],[3,0,0],[2,0,0]])
        for x in (1,2,3,4):tracker.update(np.array([x,0,0]),5,2)
        tracker.update(np.array([3.5,0,0]),2,2,minimum_index=4)
        result=tracker.update(np.array([3.,0,0]),2,2,minimum_index=4)
        self.assertGreaterEqual(result['index'],4)
        self.assertGreater(result['progress_m'],4)
        result=tracker.update(np.array([2.,0,0]),5,2,minimum_index=4)
        self.assertAlmostEqual(result['completion'],1)

    def test_allowed_parking_perimeter_requires_whole_car_inside(self):
        polygon=[[168,198],[183.5,198],[183.5,220],[168,220]]
        self.assertTrue(parking_area_contains([175,201,0],-90,(2.4,1.1),polygon))
        self.assertFalse(parking_area_contains([168.5,205,0],-90,(2.4,1.1),polygon))


class PerimeterProjectionTests(unittest.TestCase):
    def test_edge_crossing_camera_is_clipped_not_hidden(self):
        from learning.navigation_view import project_segment
        self.assertIsNotNone(project_segment([-5,2,0],[5,2,0],np.eye(4),(1920,1080)))
        self.assertIsNone(project_segment([-5,2,0],[-1,2,0],np.eye(4),(1920,1080)))
