"""PilotNet image features fused with speed and GPS/navigation route instructions."""
import numpy as np
import torch
from torch import nn
from .pilotnet import PilotNet

NAV_INDICES=(0,2,3,*range(7,17))
NAV_NAMES=('speed/15','GPS_goal_distance/100','navigation_remaining/500',*[f'waypoint_{d}m_{axis}/50' for d in (5,10,20,30,45) for axis in ('forward','right')])


def navigation_input(observation):
    # Whitelist only vehicle speed and navigation geometry, never perception answers or old controls.
    value=np.asarray(observation,dtype=np.float32)
    return value[...,list(NAV_INDICES)].copy()


class FusionPilotNet(PilotNet):
    def __init__(self):
        super().__init__()
        self.head=nn.Sequential(nn.Flatten(),nn.Linear(1152,100),nn.ReLU())
        self.navigation=nn.Sequential(nn.Linear(13,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU())
        self.fusion=nn.Sequential(nn.Linear(132,100),nn.ReLU(),nn.Linear(100,50),nn.ReLU(),nn.Linear(50,10),nn.ReLU(),nn.Linear(10,2))
    def forward(self,inputs):
        rgb,nav=inputs
        rgb=rgb.float()/255.
        yuv=torch.einsum('oc,bchw->bohw',self.rgb_to_yuv,rgb)
        visual=self.head(self.convs(yuv*self.yuv_scale-self.yuv_offset))
        raw=torch.tanh(self.fusion(torch.cat((visual,self.navigation(nav)),dim=1)))
        longitudinal=raw[:,1]
        return torch.stack((raw[:,0],longitudinal.clamp(min=0),(-longitudinal).clamp(min=0)),dim=1)
    @torch.no_grad()
    def controls(self,inputs):return self(inputs)
