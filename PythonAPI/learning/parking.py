"""Parking-bay geometry shared by collection and training."""
import math


def parking_valid(position, yaw, extent, goal):
    angle = math.radians(goal['yaw'])
    dx, dy = position[0] - goal['center'][0], position[1] - goal['center'][1]
    forward = dx * math.cos(angle) + dy * math.sin(angle)
    side = -dx * math.sin(angle) + dy * math.cos(angle)
    error = (yaw - goal['yaw'] + 180) % 360 - 180
    relative = math.radians(error)
    projected_length = abs(math.cos(relative)) * extent[0] + abs(math.sin(relative)) * extent[1]
    projected_width = abs(math.sin(relative)) * extent[0] + abs(math.cos(relative)) * extent[1]
    return bool(abs(error) <= 15 and abs(forward) + projected_length <= goal['length_m'] / 2
            and abs(side) + projected_width <= goal['width_m'] / 2)
