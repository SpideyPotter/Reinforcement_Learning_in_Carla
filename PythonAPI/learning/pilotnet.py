"""NVIDIA DAVE-2/PilotNet backbone, adapted to CARLA steering/throttle/brake.

Reference: https://arxiv.org/abs/1604.07316 (Figure 4).
Only camera pixels enter the network; no states, routes or previous controls.
"""
import torch
from torch import nn


class PilotNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.convs=nn.Sequential(
            nn.Conv2d(3,24,5,2),nn.ReLU(),nn.Conv2d(24,36,5,2),nn.ReLU(),
            nn.Conv2d(36,48,5,2),nn.ReLU(),nn.Conv2d(48,64,3),nn.ReLU(),
            nn.Conv2d(64,64,3),nn.ReLU())
        # Figure 4's 64 x 1 x 18 map contains 1152 values (its 1164 label is inconsistent).
        self.head=nn.Sequential(nn.Flatten(),nn.Linear(1152,100),nn.ReLU(),
            nn.Linear(100,50),nn.ReLU(),nn.Linear(50,10),nn.ReLU(),nn.Linear(10,3))
        self.register_buffer('rgb_to_yuv',torch.tensor([[.299,.587,.114],[-.14713,-.28886,.436],[.615,-.51499,-.10001]]))
        self.register_buffer('yuv_scale',torch.tensor([2.,1/.436,1/.615]).view(1,3,1,1))
        self.register_buffer('yuv_offset',torch.tensor([1.,0.,0.]).view(1,3,1,1))

    def forward(self,rgb):
        # Input RGB NCHW uint8, resized to 66 x 200. Fixed in-network YUV normalization.
        rgb=rgb.float()/255.
        yuv=torch.einsum('oc,bchw->bohw',self.rgb_to_yuv,rgb)
        normalized=yuv*self.yuv_scale-self.yuv_offset
        return self.head(self.convs(normalized))

    @torch.no_grad()
    def controls(self,rgb):
        raw=self(rgb)
        return torch.cat((raw[:,:1].clamp(-1,1),raw[:,1:].clamp(0,1)),dim=1)
