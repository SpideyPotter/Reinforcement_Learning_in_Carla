"""Freeze a route and seed pools from the installed CARLA map."""
from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np
import carla

from .core import Config, digest, dump, scenarios

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'carla'))


def location(v):
    return [float(v.x), float(v.y), float(v.z)]


def transform(t):
    return dict(x=t.location.x, y=t.location.y, z=t.location.z,
                pitch=t.rotation.pitch, yaw=t.rotation.yaw, roll=t.rotation.roll)


def to_transform(t):
    return carla.Transform(carla.Location(t['x'], t['y'], t['z']),
                           carla.Rotation(pitch=t['pitch'], yaw=t['yaw'], roll=t['roll']))


def stop_lines(world):
    result = []
    for light in world.get_actors().filter('traffic.traffic_light'):
        for wp in light.get_stop_waypoints():
            result.append(dict(light_id=light.get_opendrive_id(), center=location(wp.transform.location),
                               forward=location(wp.transform.get_forward_vector()),
                               half_width=wp.lane_width / 2, road_id=wp.road_id, lane_id=wp.lane_id))
    return sorted(result, key=lambda s: (s['light_id'], s['road_id'], s['lane_id']))


def freeze(client, output):
    from agents.navigation.global_route_planner import GlobalRoutePlanner
    if Path(output).exists():
        raise FileExistsError('Manifest already exists; use a new experiment directory to change it.')
    config = Config()
    world = client.load_world(config.town)
    carla_map = world.get_map()
    planner = GlobalRoutePlanner(carla_map, 2.0)
    spawns = carla_map.get_spawn_points()
    lines = stop_lines(world)
    best = None
    examined = 0
    for a, start in enumerate(spawns):
        for b, end in enumerate(spawns):
            if a == b or start.location.distance(end.location) > 500:
                continue
            path = planner.trace_route(start.location, end.location)
            if len(path) < 3:
                continue
            # Remove zero-length joins introduced by the route planner.
            clean = [path[0]]
            for wp, command in path[1:]:
                if wp.transform.location.distance(clean[-1][0].transform.location) > .05:
                    clean.append((wp, command))
            points = np.array([location(wp.transform.location) for wp, _ in clean])
            length = float(np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1).sum())
            commands = {command.name for _, command in clean}
            examined += 1
            if not 300 <= length <= 500 or not {'LEFT', 'RIGHT', 'LANEFOLLOW'} <= commands:
                continue
            applicable = [s for s in lines if any(
                wp.road_id == s['road_id'] and wp.lane_id == s['lane_id']
                and np.linalg.norm(np.asarray(location(wp.transform.location)) - s['center']) < 6
                for wp, _ in clean)]
            if not applicable:
                continue
            key = (length, a, b)
            if best is None or key < best[0]:
                best = (key, clean, applicable)
        if a % 10 == 0:
            print(f'Route enumeration: {a + 1}/{len(spawns)} start points', flush=True)
    if best is None:
        raise RuntimeError('No 300–500 m route satisfies left/right/straight/signal requirements; benchmark not frozen.')
    (length, a, b), route, applicable = best
    manifest = dict(schema_version=1, config=asdict(config), carla_version=client.get_server_version(),
                    map=carla_map.name, map_sha256=digest(carla_map.to_opendrive()),
                    start=transform(spawns[a]), goal=transform(route[-1][0].transform),
                    start_spawn=a, goal_spawn=b, length_m=length, candidates_examined=examined,
                    route=[dict(position=location(wp.transform.location), yaw=wp.transform.rotation.yaw,
                                command=command.name, lane_width=wp.lane_width, junction=wp.is_junction,
                                road_id=wp.road_id, lane_id=wp.lane_id) for wp, command in route],
                    stop_lines=applicable, scenarios=scenarios())
    manifest['sha256'] = digest(manifest)
    dump(output, manifest)
    return manifest
