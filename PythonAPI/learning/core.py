"""Simulator-independent configuration, route geometry and episode semantics."""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

COMMANDS = ('LANEFOLLOW', 'LEFT', 'RIGHT', 'STRAIGHT', 'CHANGELANELEFT', 'CHANGELANERIGHT')
DT = 0.1


def json_native(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f'{type(value).__name__} is not JSON serializable')


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False, default=json_native), encoding='utf-8')
    temporary.replace(path)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class Config:
    observation_mode: str = 'camera'
    town: str = 'Town02'
    vehicle: str = 'vehicle.tesla.model3'
    width: int = 320
    height: int = 180
    fov: float = 110.0
    physics_dt: float = 0.05
    action_ticks: int = 2
    max_seconds: float = 300.0
    speed_cap_kmh: float = 25.0
    npc_count: int = 8
    weather: str = 'ClearNoon'


def scenarios():
    result = []
    # Separate seeds for demonstration validation and online validation too.
    for split, count, base in [('train', 40, 1000), ('val', 10, 2000),
                                ('test', 10, 3000), ('validation', 10, 4000),
                                ('evaluation', 30, 5000), ('recovery', 20, 6000)]:
        for i in range(count):
            kind = ('ordinary', 'slow_lead', 'red_light')[i % 3]
            result.append(dict(id=f'{split}-{i:02d}', split=split, seed=base + i,
                               kind=kind, lead_kmh=12.0 if kind == 'slow_lead' else 20.0,
                               light_offset_s=(base + i) % 40))
    return result


def read_manifest(path):
    manifest = json.loads(Path(path).read_text(encoding='utf-8'))
    expected = manifest['sha256']
    if digest({k: v for k, v in manifest.items() if k != 'sha256'}) != expected:
        raise ValueError('Manifest checksum mismatch: do not edit a frozen experiment.')
    return manifest


def action_from_pedals(steer, throttle, brake):
    return np.asarray([np.clip(steer, -1, 1),
                       -brake if brake > 0.05 else throttle], dtype=np.float32).clip(-1, 1)


class RouteTracker:
    """Ordered local projection, with a monotonic rewarded frontier."""
    def __init__(self, points):
        self.points = np.asarray(points, dtype=float)
        self.vectors = np.diff(self.points[:, :2], axis=0)
        self.lengths = np.linalg.norm(self.vectors, axis=1)
        if len(self.lengths) < 2 or np.any(self.lengths < 1e-6):
            raise ValueError('Route needs distinct consecutive points')
        self.cumulative = np.r_[0, np.cumsum(self.lengths)]
        self.index = 0
        self.frontier = 0.0
        self.accepted_position = self.points[0, :2].copy()
        self.last_position = self.accepted_position.copy()
        self.distance_budget = 1.0

    def update(self, position, speed, corridor_half_width, minimum_index=0):
        # Search only locally: nearby parallel roads cannot jump route progress.
        lo = max(minimum_index, self.index - 3)
        hi = min(len(self.lengths), max(self.index, minimum_index) + 8)
        delta = np.asarray(position[:2]) - self.points[lo:hi, :2]
        fraction = np.clip(np.sum(delta * self.vectors[lo:hi], axis=1)
                           / self.lengths[lo:hi] ** 2, 0, 1)
        projected = self.points[lo:hi, :2] + fraction[:, None] * self.vectors[lo:hi]
        distances = np.linalg.norm(projected - position[:2], axis=1)
        best = int(np.argmin(distances))
        candidate = lo + best
        progress = self.cumulative[candidate] + fraction[best] * self.lengths[candidate]
        lateral = float(distances[best])
        plausible = max(1.0, speed * DT + 0.75)
        gained = 0.0
        inside = lateral <= corridor_half_width
        # At a bend, nearest-segment projection can jump farther than the car
        # actually travelled. Check physical displacement independently, allow a
        # small local arc-length jump, and cap reward rather than freezing tracking.
        displacement = np.linalg.norm(np.asarray(position[:2]) - self.accepted_position)
        step_distance = np.linalg.norm(np.asarray(position[:2]) - self.last_position)
        if step_distance <= plausible:
            self.distance_budget += step_distance
        self.last_position = np.asarray(position[:2]).copy()
        budget = max(plausible, self.distance_budget)
        if (inside and displacement <= budget
                and progress <= self.frontier + max(3.0, 3 * budget)):
            gained = min(plausible, max(0.0, progress - self.frontier))
            self.frontier = max(self.frontier, progress)
            self.index = candidate
            self.accepted_position = np.asarray(position[:2]).copy()
            self.distance_budget = 0.0
        return dict(progress_m=float(self.frontier), completion=float(self.frontier / self.cumulative[-1]),
                    gained_m=float(gained), lateral_m=lateral, inside=bool(inside), index=self.index)


def crosses_stop_line(previous, current, center, forward, half_width):
    p, q, c, f = (np.asarray(x, dtype=float)[:2] for x in (previous, current, center, forward))
    before, after = float((p - c) @ f), float((q - c) @ f)
    if before >= 0 or after < 0:
        return False
    crossing = p + (q - p) * (-before / max(after - before, 1e-9))
    side = np.array([-f[1], f[0]])
    return bool(abs((crossing - c) @ side) <= half_width)


class EpisodeRules:
    def __init__(self, max_seconds=300):
        self.elapsed = self.offroad = self.stuck = self.arrival_hold = 0.0
        self.previous_steer = 0.0
        self.max_seconds = max_seconds

    def step(self, state, steer):
        self.elapsed += DT
        self.offroad = 0.0 if state['inside'] else self.offroad + DT
        self.stuck = (self.stuck + DT if state['speed_mps'] < .1 and not state['blocked'] else 0.0)
        arrived = (state['completion'] >= state.get('required_completion', .98)
                   and state['goal_distance_m'] <= state.get('goal_tolerance_m', 5)
                   and state['speed_mps'] < state.get('arrival_speed_mps', 1)
                   and state.get('parking_valid', True))
        self.arrival_hold = self.arrival_hold + DT if arrived else 0.0
        reason = ''
        if state['collision']:
            reason = 'collision'
        elif state['red_violation']:
            reason = 'red_light'
        elif self.offroad > 1.0 + 1e-8:
            reason = 'offroad'
        elif arrived and self.arrival_hold >= state.get('arrival_hold_s', 0) - 1e-8:
            reason = 'success'
        elif self.stuck >= 30 - 1e-8:
            reason = 'stuck'
        elif self.elapsed >= self.max_seconds - 1e-8:
            reason = 'timeout'
        reward = (state['gained_m'] - .05 * DT
                  - .2 * max(0, state['speed_mps'] - state['speed_cap_mps']) * DT
                  - .1 * abs(steer - self.previous_steer))
        reward += {'success': 100, 'collision': -100, 'red_light': -50,
                   'offroad': -50, 'stuck': -20}.get(reason, 0)
        self.previous_steer = steer
        return float(reward), bool(reason and reason != 'timeout'), reason == 'timeout', reason
