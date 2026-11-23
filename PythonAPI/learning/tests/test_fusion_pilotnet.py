import unittest
import numpy as np
import torch
from learning.fusion_pilotnet import FusionPilotNet,navigation_input,NAV_INDICES
from learning.train_fusion_pilotnet import route_split


class FusionTests(unittest.TestCase):
    def test_whitelist_and_route_holdout(self):
        obs=np.arange(29,dtype=np.float32);nav=navigation_input(obs)
        self.assertEqual(nav.tolist(),[float(i) for i in NAV_INDICES])
        for i in (1,4,5,6,*range(17,29)):
            changed=obs.copy();changed[i]=1000
            np.testing.assert_array_equal(nav,navigation_input(changed))
        self.assertEqual(route_split('route-07'),'train')
        self.assertEqual(route_split('route-08'),'validation')
        self.assertEqual(route_split('route-09'),'validation')
    def test_learned_branches_and_mutually_exclusive_pedals(self):
        model=FusionPilotNet();rgb=torch.randint(0,256,(4,3,66,200),dtype=torch.uint8);nav=torch.randn(4,13,requires_grad=True)
        out=model((rgb,nav));self.assertEqual(out.shape,(4,3))
        self.assertTrue(torch.equal(out[:,1]*out[:,2],torch.zeros(4)))
        (out[:,0].sum()+(out[:,1]-out[:,2]).sum()).backward()
        self.assertGreater(nav.grad.abs().sum().item(),0)
        self.assertGreater(model.convs[0].weight.grad.abs().sum().item(),0)
