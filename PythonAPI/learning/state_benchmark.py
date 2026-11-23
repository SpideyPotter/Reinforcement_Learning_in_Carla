"""Small Town02 route-disjoint benchmark for the state-based milestone."""
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .benchmark import location, stop_lines, transform
from .core import Config, digest, dump
from .state_env import FEATURES


def freeze_state(client, output, npc_count=0):
    from agents.navigation.global_route_planner import GlobalRoutePlanner
    if Path(output).exists():
        raise FileExistsError('Use the frozen benchmark or choose a new output path')
    config = Config(observation_mode='state', npc_count=npc_count)
    world = client.load_world('Town02')
    carla_map = world.get_map()
    points = carla_map.get_spawn_points()
    planner = GlobalRoutePlanner(carla_map, 2)
    signals = stop_lines(world)
    candidates = []
    for a, start in enumerate(points):
        for b, end in enumerate(points):
            direct = start.location.distance(end.location)
            if a == b or not 60 <= direct <= 220:
                continue
            traced = planner.trace_route(start.location, end.location)
            clean = []
            for wp, command in traced:
                if not clean or wp.transform.location.distance(clean[-1][0].transform.location) > .05:
                    clean.append((wp, command))
            if len(clean) < 3:
                continue
            length = sum(x[0].transform.location.distance(y[0].transform.location) for x, y in zip(clean, clean[1:]))
            if 120 <= length <= 220 and {'LEFT', 'RIGHT'} & {c.name for _, c in clean}:
                candidates.append((length, a, b, clean))
        if a % 20 == 0:
            print(f'Enumerating short routes: {a + 1}/{len(points)}', flush=True)
    candidates.sort(key=lambda x: x[:3])
    routes, endpoints = [], set()
    for length, a, b, path in candidates:
        if a in endpoints or b in endpoints:
            continue
        index = len(routes)
        split = 'train' if index < 8 else ('validation' if index < 10 else 'evaluation')
        applicable = [s for s in signals if any(wp.road_id == s['road_id'] and wp.lane_id == s['lane_id']
                      and np.linalg.norm(np.asarray(location(wp.transform.location)) - s['center']) < 6 for wp, _ in path)]
        routes.append(dict(id=f'route-{index:02d}', split=split, start_spawn=a, goal_spawn=b,
                           start=transform(points[a]), goal=transform(path[-1][0].transform), length_m=length,
                           route=[dict(position=location(wp.transform.location), yaw=wp.transform.rotation.yaw,
                                       command=command.name, lane_width=wp.lane_width, junction=wp.is_junction,
                                       road_id=wp.road_id, lane_id=wp.lane_id) for wp, command in path],
                           stop_lines=applicable))
        endpoints.update((a, b))
        if len(routes) == 12:
            break
    if len(routes) != 12:
        raise RuntimeError(f'Only {len(routes)} qualifying disjoint-endpoint routes; no benchmark written')
    scenarios = []
    for i, route in enumerate(routes):
        for repeat in range(3):
            scenarios.append(dict(id=f"{route['id']}-{repeat}", route_id=route['id'], split=route['split'],
                                  kind='ordinary', seed=10000 + 100 * i + repeat,
                                  light_offset_s=repeat * 10, lead_kmh=20))
    manifest = dict(schema_version=2, config=asdict(config), features=FEATURES,
                    map=carla_map.name, carla_version=client.get_server_version(),
                    map_sha256=digest(carla_map.to_opendrive()), routes=routes, scenarios=scenarios)
    manifest.update({k: v for k, v in routes[0].items() if k not in ('id', 'split')})
    manifest['sha256'] = digest(manifest)
    dump(output, manifest)
    return manifest
