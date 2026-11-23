"""Driver-only route overlay; does not change recorded observations/actions."""
import math
import numpy as np
import pygame


def project(position, inverse, size):
    point = np.asarray(inverse) @ np.array([*position, 1.])
    if point[0] <= .5:
        return None
    width, height = size
    focal = width / 2  # 90 degree horizontal camera FOV
    return (int(width / 2 + focal * point[1] / point[0]),
            int(height / 2 - (height * 8 / 9) * point[2] / point[0]))


def project_segment(a, b, inverse, size):
    """Clip perimeter edges at the camera so they remain visible from inside."""
    matrix=np.asarray(inverse)
    a=matrix@np.array([*a,1.]);b=matrix@np.array([*b,1.])
    near=.51
    if a[0]<near and b[0]<near:
        return None
    if a[0]<near:
        a=a+(b-a)*(near-a[0])/(b[0]-a[0])
    elif b[0]<near:
        b=b+(a-b)*(near-b[0])/(a[0]-b[0])
    width,height=size
    return [(int(width/2+width/2*p[1]/p[0]),int(height/2-height*8/9*p[2]/p[0])) for p in (a,b)]


def prepare_streets(env):
    """Cache CARLA road geometry once, without another sensor or window."""
    lanes = {}
    for waypoint in env.world.get_map().generate_waypoints(3.0):
        key = (waypoint.road_id, waypoint.section_id, waypoint.lane_id)
        lanes.setdefault(key, []).append(waypoint)
    env.navigation_streets = []
    for lane in lanes.values():
        lane.sort(key=lambda w: w.s)
        if len(lane) > 1:
            env.navigation_streets.append(([(w.transform.location.x, w.transform.location.y) for w in lane],
                                           lane[0].lane_width))
    env.navigation_background = None


def result_message(outcome, flagged=False):
    if outcome == 'success':
        if flagged:
            return 'ROUTE FINISHED - FLAGGED', 'Marked unsuitable; this drive cannot be kept. Press R to retry.'
        return 'ROUTE COMPLETED', 'Destination reached. Press ENTER to KEEP and continue.'
    reasons = {
        'collision': 'You collided with an object or another vehicle.',
        'red_light': 'You crossed the stop line while the traffic light was red.',
        'offroad': 'You left the allowed route corridor for more than 1 second.',
        'stuck': 'No movement for 30 seconds outside a required traffic stop.',
        'timeout': 'The route time limit was reached.',
        'input_disconnected': 'The wheel/pedal connection was lost.',
        'invalid': 'A simulator or recording error interrupted this attempt.',
        'aborted': 'This attempt was cancelled.'}
    return 'DRIVE FAILED', reasons.get(outcome, f'Attempt ended: {outcome}.') + ' Press R to retry.'


def draw_result(screen, outcome, flagged, recovered=False, demo=False):
    title, reason = result_message(outcome, flagged)
    if demo and outcome == 'success':
        title, reason = 'PARKING COMPLETE', 'Autonomous demo finished. R resets; ESC closes. No demonstration was saved.'
    if recovered:
        title, reason = 'SAVED SUCCESS RECOVERED', 'Previous successful drive is safe. ENTER keeps it; R retries.'
    color = (12, 100, 45) if outcome == 'success' and not flagged else (145, 30, 25)
    large = pygame.font.Font(None, 54)
    small = pygame.font.Font(None, 28)
    heading, detail = large.render(title, True, 'white'), small.render(reason, True, 'white')
    width = min(screen.get_width() - 40, max(heading.get_width(), detail.get_width()) + 60)
    rect = pygame.Rect(0, 0, width, 145)
    rect.center = (screen.get_width() // 2, screen.get_height() // 2)
    pygame.draw.rect(screen, color, rect, border_radius=14)
    pygame.draw.rect(screen, 'white', rect, 2, border_radius=14)
    screen.blit(heading, (rect.centerx - heading.get_width() // 2, rect.y + 20))
    screen.blit(detail, (rect.centerx - detail.get_width() // 2, rect.y + 90))


def draw_parking_bay(screen, env, camera_transform, font):
    goal = env.manifest.get('parking_goal')
    if not goal:
        return
    center = np.array(goal['center'], dtype=float)
    pose = env.ego.get_transform()
    if np.linalg.norm(center[:2] - [pose.location.x, pose.location.y]) > 75:
        return
    center[2] += .12
    angle = math.radians(goal['yaw'])
    forward = np.array([math.cos(angle), math.sin(angle), 0.])
    right = np.array([-forward[1], forward[0], 0.])
    inverse = camera_transform.get_inverse_matrix()
    size = screen.get_size()
    def point(position):
        return project(position, inverse, size)
    corners = [point(center + a * goal['length_m']/2 * forward + b * goal['width_m']/2 * right)
               for a,b in [(-1,-1),(-1,1),(1,1),(1,-1)]]
    aligned = getattr(env, 'last_info', {}).get('parking_valid', False)
    color = (40, 255, 100) if aligned else (255, 220, 30)
    if all(c is not None for c in corners):
        layer = pygame.Surface(size, pygame.SRCALPHA)
        pygame.draw.polygon(layer, (*color, 55), corners)
        screen.blit(layer, (0, 0))
        pygame.draw.lines(screen, (10, 15, 20), True, corners, 14)
        pygame.draw.lines(screen, color, True, corners, 8)
    # Arrow always follows the target bay orientation, not the vehicle's heading.
    tail = point(center - forward * 2.3)
    tip = point(center + forward * 2.3)
    left = point(center + forward * .9 + right * .85)
    right_point = point(center + forward * .9 - right * .85)
    if all(p is not None for p in (tail, tip, left, right_point)):
        pygame.draw.line(screen, (5, 20, 30), tail, tip, 16)
        pygame.draw.line(screen, (80, 230, 255), tail, tip, 9)
        pygame.draw.polygon(screen, (5, 20, 30), [tip, left, right_point])
        pygame.draw.polygon(screen, (80, 230, 255), [tip, left, right_point], 5)
    def label(text, position, background):
        projected = point(position)
        if projected is None or not (0 <= projected[0] < size[0] and 0 <= projected[1] < size[1]):
            return
        surface = font.render(text, True, 'white', background)
        x = max(5, min(size[0] - surface.get_width() - 5, projected[0] - surface.get_width()/2))
        y = max(5, min(size[1] - surface.get_height() - 5, projected[1] - surface.get_height()/2))
        screen.blit(surface, (x, y))
    label('FRONT - FACE THIS WAY', center + forward * 3.8 + [0, 0, .6], (5, 70, 90))
    label('ALIGNED - HOLD BRAKE 2s' if aligned else 'PARK WHOLE CAR INSIDE YELLOW BOX',
          center - forward * 3.8 + [0, 0, .25], (10, 95, 40) if aligned else (115, 80, 5))


def draw_allowed_perimeter(screen, env, camera_transform, font):
    if not env.manifest.get('allowed_parking_area') and not env.manifest.get('interactive_test'):
        return
    inverse = camera_transform.get_inverse_matrix()
    size = screen.get_size()
    route = env.manifest['route']
    def p(point):
        return project(point, inverse, size)
    for a,b in zip(route[max(0,env.tracker.index-3):env.tracker.index+32],
                   route[max(0,env.tracker.index-3)+1:env.tracker.index+33]):
        if a['road_id'] == -1:
            continue
        edges=[]
        for waypoint in (a,b):
            angle=math.radians(waypoint['yaw'])
            side=np.array([-math.sin(angle),math.cos(angle),0.])
            center=np.array(waypoint['position'])+[0,0,.15]
            edges.append([center-side*waypoint['lane_width']/2,center+side*waypoint['lane_width']/2])
        for side in (0,1):
            segment=project_segment(edges[0][side],edges[1][side],inverse,size)
            if segment:
                pygame.draw.line(screen,(8,25,30),*segment,7)
                pygame.draw.line(screen,(65,215,255),*segment,3)
    polygon=env.manifest.get('allowed_parking_area', [])
    for a,b in zip(polygon,polygon[1:]+polygon[:1]):
        segment=project_segment([*a,.15],[*b,.15],inverse,size)
        if segment:
            pygame.draw.line(screen,(8,25,30),*segment,10)
            pygame.draw.line(screen,(65,215,255),*segment,5)
    stage=env.manifest.get('reverse_stage')
    if stage and not env.reverse_stage_reached:
        center=np.array(stage['center'])+[0,0,.2]
        left,right=p(center+[-1.5,0,0]),p(center+[1.5,0,0])
        if left and right:
            pygame.draw.line(screen,(255,150,35),left,right,9)
            label_point=p(center+[0,0,1])
            if label_point and 0<label_point[0]<size[0] and 0<label_point[1]<size[1]:
                label=font.render('STOP HERE - THEN Q FOR REVERSE',True,'white',(120,60,5))
                screen.blit(label,(label_point[0]-label.get_width()/2,label_point[1]))


def draw_navigation(screen, env, camera_transform, font, mode='driving'):
    route = env.manifest['route']
    index = env.tracker.index
    size = screen.get_size()
    draw_allowed_perimeter(screen, env, camera_transform, font)
    draw_parking_bay(screen, env, camera_transform, font)
    # Always-visible overview, so the goal is clear even beyond a turn.
    rect = pygame.Rect(size[0] - 300, 15, 285, 300)
    pygame.draw.rect(screen, (12, 22, 32), rect, border_radius=12)
    screen.blit(font.render('ROUTE / PARK' if 'parking_goal' in env.manifest else 'ROUTE / STOP', True, (230, 245, 255)), (rect.x + 15, rect.y + 10))
    xy = np.array([p['position'][:2] for p in route])
    low, high = xy.min(axis=0) - 30, xy.max(axis=0) + 30
    scale = min(235 / max(high[0] - low[0], 1), 215 / max(high[1] - low[1], 1))
    def map_point(p):
        return (int(rect.centerx + (p[0] - (low[0] + high[0]) / 2) * scale),
                int(rect.y + 155 + (p[1] - (low[1] + high[1]) / 2) * scale))
    key = (env.scenario['route_id'], size)
    cached = getattr(env, 'navigation_background', None)
    if cached is None or cached[0] != key:
        background = pygame.Surface(rect.size)
        background.fill((12, 22, 32))
        for lane, lane_width in getattr(env, 'navigation_streets', []):
            points = [(map_point(p)[0] - rect.x, map_point(p)[1] - rect.y) for p in lane]
            pygame.draw.lines(background, (65, 77, 89), False, points, max(2, round(lane_width * scale)))
        env.navigation_background = (key, background)
    # Clip surrounding roads inside the map, leaving its title and legend clear.
    old_clip = screen.get_clip()
    screen.set_clip(pygame.Rect(rect.x + 5, rect.y + 42, rect.width - 10, rect.height - 82))
    screen.blit(env.navigation_background[1], rect.topleft)
    screen.set_clip(old_clip)
    if env.manifest.get('allowed_parking_area'):
        boundary=[map_point(p) for p in env.manifest['allowed_parking_area']]
        pygame.draw.polygon(screen,(65,215,255),boundary,2)
    mapped = [map_point(p) for p in xy]
    pygame.draw.lines(screen, (65, 85, 95), False, mapped, 9)
    if len(mapped[index:]) > 1:
        pygame.draw.lines(screen, (40, 255, 90), False, mapped[index:], 5)
    parking = env.manifest.get('parking_goal')
    if parking:
        angle = math.radians(parking['yaw'])
        forward = np.array([math.cos(angle), math.sin(angle)])
        right = np.array([-forward[1], forward[0]])
        center_xy = np.array(parking['center'][:2])
        corners = [map_point(center_xy + a * parking['length_m']/2 * forward + b * parking['width_m']/2 * right)
                   for a,b in [(-1,-1),(-1,1),(1,1),(1,-1)]]
        pygame.draw.polygon(screen, (255, 210, 50), corners, 3)
        screen.blit(font.render('PARK', True, (255, 220, 70)), (mapped[-1][0] - 25, mapped[-1][1] - 30))
    else:
        pygame.draw.circle(screen, (255, 60, 75), mapped[-1], 10)
        screen.blit(font.render('STOP', True, (255, 100, 110)), (mapped[-1][0] - 24, mapped[-1][1] - 30))
    pose = env.ego.get_transform()
    center = np.array(map_point((pose.location.x, pose.location.y)))
    yaw = math.radians(pose.rotation.yaw)
    direction = np.array([math.cos(yaw), math.sin(yaw)])
    side = np.array([-direction[1], direction[0]])
    pygame.draw.polygon(screen, (70, 185, 255), [center + direction * 13,
                         center - direction * 9 + side * 8, center - direction * 9 - side * 8])
    screen.blit(font.render('Blue: YOU  Yellow: PARK' if parking else 'Blue: YOU   Red: STOP', True, (220, 235, 245)), (rect.x + 12, rect.bottom - 30))
    remaining = max(0., env.tracker.cumulative[-1] - env.tracker.cumulative[index])
    instruction = f'FOLLOW TOP-RIGHT MAP  |  GOAL IN {remaining:.0f} m'
    for waypoint in route[index:]:
        turn_distance = np.linalg.norm(np.array(waypoint['position'][:2]) - [pose.location.x, pose.location.y])
        if turn_distance > 35:
            break
        angle = (waypoint['yaw'] - route[index]['yaw'] + 180) % 360 - 180
        if abs(angle) >= 35:
            instruction = f'TURN {"RIGHT" if angle > 0 else "LEFT"} IN {turn_distance:.0f} m - OBEY SIGNAL'
            break
    if parking and remaining < 30:
        instruction = 'ENTER PARKING LOT - SLOW DOWN; FOLLOW MAP'
    if remaining < 12:
        instruction = 'PARK IN YELLOW BAY - ALIGN AND HOLD BRAKE 2s' if parking else 'BRAKE - STOP AT THE MAP DESTINATION'
    stage=env.manifest.get('reverse_stage')
    if stage and remaining < 35:
        if not env.reverse_stage_reached:
            instruction = 'DRIVE PAST BAY TO ORANGE LINE; STOP FACING ARROW'
        else:
            instruction = 'Q: SELECT REVERSE - BACK INTO YELLOW BAY; HOLD BRAKE 2s'
    if parking and getattr(env, 'last_info', {}).get('parking_valid'):
        instruction = f'IN PARKING BAY - HOLD BRAKE {max(0.,2-env.rules.arrival_hold):.1f}s'
    text = font.render(instruction, True, (255, 255, 255), (10, 65, 30))
    screen.blit(text, ((size[0] - text.get_width()) // 2, size[1] - 65))

    if env.manifest.get('allowed_parking_area'):
        info=getattr(env,'last_info',{})
        inside=info.get('inside',True)
        text='INSIDE ALLOWED AREA - CYAN BOUNDARY' if inside else f"OUTSIDE ALLOWED AREA - RETURN NOW ({env.rules.offroad:.1f}s)"
        label=font.render(text,True,(100,230,255) if inside else (255,100,80),(10,25,35))
        screen.blit(label,(18,175))
    signal = next_signal(env)
    if signal:
        state, seconds, distance = signal
        if mode == 'finished':
            message = 'ATTEMPT ENDED - R TO RETRY'
        elif state == 'green':
            message = f'GREEN - PROCEED IF CLEAR | {math.ceil(seconds)}s TO YELLOW'
        else:
            message = f'{state.upper()} - STOP | GREEN IN {math.ceil(seconds)}s'
        message += f' | SIGNAL {distance:.0f}m'
        if mode in ('ready', 'paused'):
            message += ' | TIMER PAUSED'
        color = (15, 110, 45) if state == 'green' else (155, 35, 25)
        label = font.render(message, True, 'white', color)
        screen.blit(label, ((size[0] - label.get_width()) // 2, size[1] - 105))


def next_signal(env):
    from .signal_timing import signal_phase
    front = env._front()
    pose = env.ego.get_transform()
    heading = np.array([math.cos(math.radians(pose.rotation.yaw)), math.sin(math.radians(pose.rotation.yaw))])
    candidates = []
    for i, line in enumerate(env.manifest['stop_lines']):
        delta = np.asarray(line['center'])[:2] - front[:2]
        forward = np.asarray(line['forward'])[:2]
        ahead = float(delta @ forward)
        side = abs(delta[0] * -forward[1] + delta[1] * forward[0])
        if ahead >= -.2 and side < line['half_width'] + 2 and heading @ forward > .5:
            candidates.append((max(0., ahead), line))
    if not candidates:
        return None
    distance, line = min(candidates, key=lambda candidate: candidate[0])
    # The last physics tick used (tick_number - 1) * dt, not wall-clock time.
    seconds = max(0, env.tick_number - 1) * env.config.physics_dt
    for group in env.groups:
        identifiers = [light.get_opendrive_id() for light in group]
        if line['light_id'] in identifiers:
            state, countdown = signal_phase(seconds, env.scenario['light_offset_s'],
                identifiers.index(line['light_id']), len(group), env.scenario['kind'] == 'red_light')
            return state, countdown, distance
    return None
