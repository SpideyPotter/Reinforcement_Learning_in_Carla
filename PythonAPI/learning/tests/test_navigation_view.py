import unittest
import numpy as np
from learning.navigation_view import project


class ProjectionTests(unittest.TestCase):
    def test_camera_coordinates_and_points_behind_view(self):
        inverse = np.eye(4)
        self.assertEqual(project((10, 0, 0), inverse, (1920, 1080)), (960, 540))
        self.assertEqual(project((10, 10, 0), inverse, (1920, 1080)), (1920, 540))
        self.assertIsNone(project((-1, 0, 0), inverse, (1920, 1080)))
        self.assertLess(project((10, 0, 2), inverse, (1920, 1080))[1], 540)
