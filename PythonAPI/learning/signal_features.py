"""Signal sensing shared by replayed human observations and live direct driving."""
import math
import numpy as np


def upcoming_signal(front,yaw,lines,state_for):
    angle=math.radians(yaw);forward=np.array([math.cos(angle),math.sin(angle)])
    right=np.array([-forward[1],forward[0]])
    distance,state=50.,'unknown'
    for line in lines:
        delta=np.array(line['center'][:2])-np.asarray(front)[:2]
        along=float(delta@forward);side=abs(float(delta@right))
        if (0<=along<distance and side<=line['half_width']+1 and
                forward@np.asarray(line['forward'][:2])>.5):
            distance,state=along,state_for(line['light_id'])
    return [distance/50,*[float(state==s) for s in ('red','yellow','green','unknown')]]
