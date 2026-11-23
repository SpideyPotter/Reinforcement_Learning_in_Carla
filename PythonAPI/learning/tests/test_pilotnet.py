import unittest
import numpy as np
import torch
from learning.pilotnet import PilotNet
from learning.train_pilotnet import route_split,metrics


class PilotNetTests(unittest.TestCase):
    def test_paper_feature_shape_and_actuator_gradients(self):
        model=PilotNet();x=torch.randint(0,256,(2,3,66,200),dtype=torch.uint8)
        self.assertEqual(model.convs(torch.zeros(2,3,66,200)).shape,(2,64,1,18))
        y=model(x);self.assertEqual(y.shape,(2,3));y.sum().backward()
        self.assertTrue(torch.isfinite(model.convs[0].weight.grad).all())
        self.assertGreater(model.convs[0].weight.grad.abs().sum(),0)
    def test_route_holdout_and_per_control_metrics(self):
        self.assertEqual(route_split('route-07'),'train')
        for route in ('route-08','route-09'):self.assertEqual(route_split(route),'validation')
        with self.assertRaises(ValueError):route_split('route-10')
        result=metrics(np.zeros((2,3)),np.ones((2,3)))
        self.assertEqual(result['steering']['mae'],1)
