"""Mouse-selected routes using CARLA's official GlobalRoutePlanner (MIT).

Planning reference: carla-simulator/carla PythonAPI/carla/agents/navigation/
global_route_planner.py and carla-simulator/ros-bridge carla_waypoint_publisher.
Planning supplies route geometry; the learned policy supplies vehicle controls.
"""
import copy
import math
import logging
from datetime import datetime
from pathlib import Path

import carla
import numpy as np
import pygame
import networkx as nx

from .benchmark import location, stop_lines, transform
from .core import digest, dump, read_manifest


class MapProjection:
    def __init__(self, points, rect):
        self.rect = pygame.Rect(rect)
        xy = np.asarray(points)[:, :2]
        self.center = (xy.min(0) + xy.max(0)) / 2
        span = xy.max(0) - xy.min(0) + 24
        self.scale = min(self.rect.width / span[0], self.rect.height / span[1])

    def screen(self, point):
        return tuple(np.rint((np.asarray(point)[:2] - self.center) * self.scale + self.rect.center).astype(int))

    def world(self, point):
        return (np.asarray(point) - self.rect.center) / self.scale + self.center


def route_rows(path):
    rows = []
    for wp, command in path:
        p = location(wp.transform.location)
        if rows and np.linalg.norm(np.asarray(p)[:2] - rows[-1]['position'][:2]) < .05:
            continue
        if command.name.startswith('CHANGELANE'):
            raise ValueError('This route requires a lane change. Choose different points.')
        rows.append(dict(position=p, yaw=wp.transform.rotation.yaw, command=command.name,
                         lane_width=wp.lane_width, junction=wp.is_junction,
                         road_id=wp.road_id, lane_id=wp.lane_id))
    return rows


def build_manifest(template, world, planner, points, parking=False):
    """Build a separate interactive manifest; never edit the training benchmark."""
    if len(points) < 2:
        raise ValueError('Choose A and B first.')
    original = template['routes'][0]
    tail = []
    destinations = list(points)
    if parking:
        first_lot = next(i for i, row in enumerate(original['route']) if row['road_id'] == -1)
        entry = original['route'][first_lot - 1]
        destinations[-1] = world.get_map().get_waypoint(carla.Location(*entry['position']))
        tail = copy.deepcopy(original['route'][first_lot:])
    path = []
    for a, b in zip(destinations, destinations[1:]):
        # The official planner stores its previous turn decision on the instance.
        from agents.navigation.local_planner import RoadOption
        planner._previous_decision = RoadOption.VOID
        planner._intersection_end_node = -1
        segment = planner.trace_route(a.transform.location, b.transform.location)
        if not segment:
            raise ValueError('No connected road route. Choose a different lane or destination.')
        # CARLA can overshoot B by one sampling interval. Stop at its nearest sample.
        nearest = min(range(len(segment)), key=lambda i: segment[i][0].transform.location.distance(b.transform.location))
        if segment[nearest][0].transform.location.distance(b.transform.location) > 5:
            raise ValueError('Planner did not reach the selected destination.')
        path.extend(segment[:nearest + 1])
    rows = route_rows(path)
    for row in tail:
        if np.linalg.norm(np.asarray(row['position'])[:2] - rows[-1]['position'][:2]) > .05:
            rows.append(row)
    xy = np.array([r['position'][:2] for r in rows])
    gaps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    length = float(gaps.sum())
    if len(rows) < 3 or length < 20:
        raise ValueError('Choose a route at least 20 metres long.')
    if np.any(gaps > 6):
        raise ValueError('Planner returned a discontinuous route; choose different points.')
    result = {k: copy.deepcopy(template[k]) for k in
              ('schema_version', 'config', 'features', 'map', 'carla_version', 'map_sha256', 'action_mode')}
    for key in ('motion_features','observation_revision','reward_revision','policy_contract'):
        if key in template:result[key]=copy.deepcopy(template[key])
    if digest(world.get_map().to_opendrive()) != result['map_sha256']:
        raise ValueError('Select routes in the trained Town02 map.')
    result['config']['max_seconds'] = max(900., length / 1.5 + 180)
    start = transform(destinations[0].transform)
    start['z'] += .5
    goal = dict(start, **dict(zip(('x', 'y', 'z'), rows[-1]['position'])), yaw=rows[-1]['yaw'])
    keys = {(r['road_id'], r['lane_id']) for r in rows}
    lines = [line for line in stop_lines(world) if (line['road_id'], line['lane_id']) in keys]
    route = dict(id='custom', split='train', start=start, goal=goal, route=rows,
                 length_m=length, stop_lines=lines, start_spawn=None, goal_spawn=None,
                 destination_kind='parking' if parking else 'road_stop')
    if parking:
        for key in ('parking_goal', 'allowed_parking_area'):
            route[key] = copy.deepcopy(original[key])
    result.update(route)
    result['routes'] = [route]
    result['scenarios'] = [dict(id='custom-0', route_id='custom', split='train', kind='ordinary',
                                seed=17001, light_offset_s=0, lead_kmh=20)]
    result['interactive_test'] = True
    result['selection'] = [transform(w.transform) for w in destinations]
    result['sha256'] = digest(result)
    return result


class RoutePicker:
    def __init__(self, screen, template_path):
        from agents.navigation.global_route_planner import GlobalRoutePlanner
        self.screen = screen
        self.template = read_manifest(template_path)
        if self.template['action_mode'] not in ('steer_longitudinal','steer_throttle_brake'):
            raise ValueError('Route picker requires a learned actuator policy manifest')
        client = carla.Client('127.0.0.1', 2000)
        client.set_timeout(30)
        self.world = client.get_world()
        if self.world.get_map().name.split('/')[-1] != self.template['config']['town']:
            self.world = client.load_world(self.template['config']['town'])
        self.wmap = self.world.get_map()
        self.planner = GlobalRoutePlanner(self.wmap, 2.)
        # Preserve the user's no-lane-change preference in route search itself.
        self.planner._graph.remove_edges_from([(u, v) for u, v, data in self.planner._graph.edges(data=True)
                                              if data['type'].name.startswith('CHANGELANE')])
        waypoints = self.wmap.generate_waypoints(2.)
        self.candidates = [w for w in waypoints if not w.is_junction]
        self.xy = np.array([location(w.transform.location)[:2] for w in self.candidates])
        lanes = {}
        for wp in waypoints:
            lanes.setdefault((wp.road_id, wp.section_id, wp.lane_id), []).append(wp)
        self.lanes = [sorted(lane, key=lambda w: w.s) for lane in lanes.values() if len(lane) > 1]
        self.projection = MapProjection(self.xy, (35, 155, screen.get_width() - 70, screen.get_height() - 260))
        self.points = []
        self.parking = False
        self.manifest = None
        self.message = 'Click a road for A, then B. Arrows show the selected driving direction.'
        self.font = pygame.font.Font(None, 27)
        self.large = pygame.font.Font(None, 38)
        self.background = pygame.Surface(screen.get_size())
        self.background.fill((10, 20, 30))
        for lane in self.lanes:
            pygame.draw.lines(self.background, (65, 83, 99), False,
                              [self.projection.screen(location(w.transform.location)) for w in lane],
                              max(3, round(lane[0].lane_width * self.projection.scale)))
            for wp in lane[8::18]:
                p=np.array(self.projection.screen(location(wp.transform.location)))
                f=wp.transform.get_forward_vector()
                forward=np.array([f.x,f.y]);side=np.array([-f.y,f.x])
                pygame.draw.lines(self.background,(130,153,170),False,
                                  [p-forward*3+side*3,p+forward*3,p-forward*3-side*3],1)

    def choose(self, pixel, via=False):
        if not self.projection.rect.collidepoint(pixel):
            return
        world = self.projection.world(pixel)
        distances = np.linalg.norm(self.xy - world, axis=1)
        i = int(np.argmin(distances))
        if distances[i] > 10:
            self.message = 'Click closer to a road. Off-road clicks are not valid destinations.'
            return
        if via and len(self.points) >= 2:
            self.points.insert(-1, self.candidates[i])
        elif len(self.points) < 2:
            self.points.append(self.candidates[i])
        else:
            self.points[-1] = self.candidates[i]
            self.parking = False
        self.rebuild()

    def rebuild(self):
        self.manifest = None
        if len(self.points) < 2:
            self.message = ('A selected. Click B.' if not self.template['routes'][0].get('parking_goal') else 'A selected. Click B, or press K to use the known parking bay.') if self.points else 'Click A then B.'
            return
        try:
            self.manifest = build_manifest(self.template, self.world, self.planner, self.points, self.parking)
            kind = 'PARK IN BAY' if self.parking else 'STOP AT B'
            self.message = f"{self.manifest['length_m']:.0f} m | {kind} | ENTER drives this route"
        except (ValueError, RuntimeError, KeyError, IndexError, nx.NetworkXException) as exc:
            self.message = str(exc)

    def render(self):
        screen = self.screen
        screen.blit(self.background, (0, 0))
        lines = ['PICK YOUR ROUTE - A TO B',
                 'Click: A then B / replace B | Shift+click: add via point'+(' | K: parking lot destination' if self.template['routes'][0].get('parking_goal') else ''),
                 'Enter: drive preview | Backspace: undo | C: clear | Esc: close',
                 'SAC 200K - learned steering and pedals. Goal: reach B and stop.' if self.template['action_mode']=='steer_longitudinal' else 'Road destination: stop in-lane. K: parking bay. Direct learned actuators.' if self.template['action_mode']=='steer_throttle_brake' else 'Road destinations stop in-lane. K uses the tested parking bay. Learned vehicle controls.']
        for i, line in enumerate(lines):
            screen.blit((self.large if i == 0 else self.font).render(line, True, 'white'), (30, 12 + i * 33))
        if self.manifest:
            pygame.draw.lines(screen, (45, 255, 125), False,
                              [self.projection.screen(r['position']) for r in self.manifest['route']], 4)
        for i, wp in enumerate(self.points):
            p = np.array(self.projection.screen(location(wp.transform.location)))
            color = (65, 185, 255) if i == 0 else (255, 215, 60)
            f = wp.transform.get_forward_vector()
            direction = np.array([f.x, f.y])
            side = np.array([-f.y, f.x])
            if self.parking and i==len(self.points)-1 and self.manifest:
                goal=self.manifest['parking_goal'];p=np.array(self.projection.screen(goal['center']))
                yaw=math.radians(goal['yaw']);direction=np.array([math.cos(yaw),math.sin(yaw)])
                side=np.array([-direction[1],direction[0]])
            pygame.draw.polygon(screen, color, [p + direction * 17, p - direction * 10 + side * 9, p - direction * 10 - side * 9])
            label = 'A' if i == 0 else ('PARK' if self.parking else 'B') if i == len(self.points) - 1 else str(i)
            screen.blit(self.large.render(label, True, color, (10, 20, 30)), (p[0] + 14, p[1] - 25))
        screen.blit(self.font.render(self.message, True, (100, 255, 170) if self.manifest else (255, 210, 100)),
                    (30, screen.get_height() - 82))
        screen.blit(self.font.render('New routes are exploratory tests; they do not change training data or official benchmark scores.', True, (180, 195, 210)),
                    (30, screen.get_height() - 45))

    def run(self, output):
        logging.getLogger('learned-demo').info('PICKER READY: select A and B; Enter drives; K parking; M returns after driving')
        clock = pygame.time.Clock()
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    return None
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    self.choose(event.pos, bool(pygame.key.get_mods() & pygame.KMOD_SHIFT))
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_c:
                        self.points = []; self.parking = False; self.manifest = None
                        self.message = 'Cleared. Click A then B.'
                    elif event.key == pygame.K_BACKSPACE and self.points:
                        self.points.pop(-2 if len(self.points) > 2 else -1)
                        self.parking = False
                        self.rebuild()
                    elif event.key == pygame.K_k and self.points:
                        if not self.template['routes'][0].get('parking_goal'):
                            self.message='Destination-only test: click B on a road; parking is not required.'
                            continue
                        goal = self.template['routes'][0]['parking_goal']['center']
                        wp = self.wmap.get_waypoint(carla.Location(*goal))
                        if len(self.points) == 1: self.points.append(wp)
                        self.parking = True
                        self.rebuild()
                    elif event.key == pygame.K_RETURN and self.manifest:
                        path = Path(output) / datetime.now().strftime('custom-%Y%m%d-%H%M%S-%f') / 'manifest.json'
                        dump(path, self.manifest)
                        logging.getLogger('learned-demo').info('CUSTOM ROUTE: %s; %.0f m',path,self.manifest['length_m'])
                        return path
            self.render()
            pygame.display.flip()
            clock.tick(30)
