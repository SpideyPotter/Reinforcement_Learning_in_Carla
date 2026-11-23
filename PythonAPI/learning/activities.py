"""Activity-route geometry and progress; no keyboard-triggered parking success."""
import math
import numpy as np


def point_inside(point, polygon):
    x,y=point[:2]
    inside=False
    for a,b in zip(polygon, polygon[1:]+polygon[:1]):
        if (a[1]>y)!=(b[1]>y) and x < (b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0]:
            inside=not inside
    return inside


def parking_area_contains(position, yaw, extent, polygon):
    theta=math.radians(yaw)
    f=np.array([math.cos(theta),math.sin(theta)])
    r=np.array([-f[1],f[0]])
    center=np.asarray(position[:2])
    return all(point_inside((center+a*extent[0]*f+b*extent[1]*r).tolist(),polygon)
               for a,b in ((-1,-1),(-1,1),(1,1),(1,-1)))
