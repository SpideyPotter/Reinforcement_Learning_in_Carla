#!/usr/bin/env python

"""
CARLA HIL driving data collector.

Drive the ego car with physical pedals (the Blue Pill USB joystick by
default, or an Arduino over serial) and a steering wheel or the keyboard.
Use --gamepad for a PS4 controller (left stick / R2 / L2), and
--route-episode to save one A-to-B attempt and stop at its terminal outcome.
The simulation runs in
synchronous mode at a fixed rate, so every CSV row is exactly one simulation
frame and every image listed in that row was rendered at that same frame.

Each session folder contains:
    telemetry.csv     one row per frame: inputs, applied control, vehicle
                      state, lane / traffic light / lead vehicle labels
    images/<camera>/  one image per camera per logged frame
    meta.json         settings, camera intrinsics and extrinsics, columns
    recording.log     CARLA recorder file (replay with start_replaying.py)

Keys:
    A/D or LEFT/RIGHT : keyboard steering (when no wheel is used)
    Q                 : toggle reverse
    SPACE             : hand brake
    P                 : pause / resume logging (simulation keeps running)
    F                 : flag / unflag frames as bad (build_dataset.py drops them)
    BACKSPACE         : move ego to a new spawn point (starts a new episode)
    C                 : next weather preset
    N                 : new route
    ESC               : stop and save

Arduino serial format, one line per sample:
    accel,brake          accel and brake in 0..100
    accel,brake,steer    steer in -100..100 (used with --steer arduino)
"""

from __future__ import print_function

import argparse
import csv
import json
import math
import os
import queue
import random
import re
import sys
import threading
import time
from datetime import datetime

os.environ.setdefault("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1")

import carla
from carla import ColorConverter as cc

try:
    import pygame
except ImportError:
    raise RuntimeError("cannot import pygame, make sure pygame package is installed")

sys.path.append(os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "carla"))

try:
    from agents.navigation.global_route_planner import GlobalRoutePlanner  # pylint: disable=import-error
    from agents.navigation.local_planner import RoadOption  # pylint: disable=import-error
    ROUTE_IMPORT_ERROR = None
except ImportError as route_import_error:
    GlobalRoutePlanner = None
    RoadOption = None
    ROUTE_IMPORT_ERROR = route_import_error


# ==============================================================================
# -- Configuration -------------------------------------------------------------
# ==============================================================================

DATA_ROOT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "pedal_dataset"
)

# Camera mounting points relative to the ego vehicle.
CAMERA_RIG = [
    ("front", carla.Location(x=1.5, y=0.0, z=1.65), carla.Rotation(pitch=0, yaw=0, roll=0)),
    ("left", carla.Location(x=1.0, y=-0.35, z=1.55), carla.Rotation(pitch=-3, yaw=-40, roll=0)),
    ("right", carla.Location(x=1.0, y=0.35, z=1.55), carla.Rotation(pitch=-3, yaw=40, roll=0)),
]

# Pedal commands fall back to full brake if serial data is older than this.
SERIAL_TIMEOUT_SECONDS = 1.0
# How long to wait for a sensor to deliver the current frame.
SENSOR_TIMEOUT_SECONDS = 2.0

KEYBOARD_MAX_STEER = 0.7

# USB vendor id of the Blue Pill USBComposite firmware (1EAF), as it appears in
# SDL joystick GUIDs (little-endian, characters 8..12).
BLUEPILL_GUID_VID = "af1e"

LEAD_MAX_DISTANCE = 80.0
LEAD_HALF_WIDTH = 1.6
PEDESTRIAN_HALF_WIDTH = 2.5

ROUTE_RESOLUTION = 2.0
ROUTE_MIN_LENGTH = 150.0
ROUTE_LOOKAHEAD = 100.0
OFF_ROUTE_DISTANCE = 10.0

# Substrings that identify a joystick as a steering wheel for --steer auto.
WHEEL_NAME_HINTS = ("wheel", "g29", "g920", "g923", "t300", "t150", "t248",
                    "thrustmaster", "fanatec", "moza", "simagic", "racing")

CSV_COLUMNS = [
    "session_id", "episode_id", "frame", "sim_time_s", "wall_time",
    "episode_end", "goal_distance_m",
    "pedal_valid", "accel_pct", "brake_pct",
    "steer_source", "steer_input",
    "throttle", "brake", "steer", "hand_brake", "reverse", "gear",
    "speed_mps", "speed_limit_kmh",
    "x", "y", "z", "yaw", "pitch", "roll",
    "vel_x", "vel_y", "vel_z",
    "ang_vel_x_degps", "ang_vel_y_degps", "ang_vel_z_degps",
    "imu_accel_x", "imu_accel_y", "imu_accel_z",
    "imu_gyro_x_radps", "imu_gyro_y_radps", "imu_gyro_z_radps", "imu_compass_rad",
    "road_id", "lane_id", "is_junction", "lane_width_m",
    "lane_offset_m", "heading_error_deg",
    "traffic_light_state", "at_traffic_light",
    "route_id", "route_option", "next_command", "next_command_dist_m", "off_route",
    "lead_actor_id", "lead_type", "lead_gap_m", "lead_speed_mps",
    "lead_closing_mps", "lead_ttc_s",
    "pedestrian_ahead_m",
    "collision_count", "collision_intensity", "collision_with",
    "lane_invasion",
    "weather",
    "driver_flag",
]


# ==============================================================================
# -- Helpers -------------------------------------------------------------------
# ==============================================================================


def clamp(value, low, high):
    return max(low, min(high, value))


def dot(a, b):
    return a.x * b.x + a.y * b.y + a.z * b.z


def wrap_degrees(angle):
    return (angle + 180.0) % 360.0 - 180.0


def find_weather_presets():
    rgx = re.compile('.+?(?:(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|$)')
    name = lambda x: ' '.join(m.group(0) for m in rgx.finditer(x))
    presets = [x for x in dir(carla.WeatherParameters) if re.match('[A-Z].+', x)]
    return [(x, getattr(carla.WeatherParameters, x), name(x)) for x in presets]


def sample_axis(joystick, axis, samples=25):
    total = 0.0
    for _ in range(samples):
        pygame.event.pump()
        total += joystick.get_axis(axis)
        time.sleep(0.01)
    return total / samples


def pedal_from_axis(raw, rest, deadzone):
    """Map a HID axis to 0..1 using the resting value as zero."""
    if rest >= 0.2:
        span = rest - (-1.0)
        pressed = (rest - raw) / max(span, 0.15)
    else:
        span = 1.0 - rest
        pressed = (raw - rest) / max(span, 0.15)

    pressed = clamp(pressed, 0.0, 1.0)
    if pressed < deadzone:
        return 0.0
    return (pressed - deadzone) / (1.0 - deadzone)


def camera_intrinsics(width, height, fov):
    focal = width / (2.0 * math.tan(math.radians(fov) / 2.0))
    return [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]]


def transform_to_dict(transform):
    loc, rot = transform.location, transform.rotation
    return {"x": loc.x, "y": loc.y, "z": loc.z,
            "pitch": rot.pitch, "yaw": rot.yaw, "roll": rot.roll}


# ==============================================================================
# -- Pedal inputs --------------------------------------------------------------
# ==============================================================================


class SerialPedals(object):
    """Reads 'accel,brake[,steer]' lines from an Arduino on a background thread."""

    def __init__(self, port, baud):
        try:
            import serial
        except ImportError:
            raise RuntimeError("cannot import serial, make sure pyserial package is installed")
        self.name = "serial %s" % port
        self._serial_module = serial
        self._serial = serial.Serial(port, baud, timeout=0.1)
        # Opening the port resets most Arduino boards.
        time.sleep(2.0)
        self._serial.reset_input_buffer()

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._accel = 0.0
        self._brake = 0.0
        self._steer = None
        self._last_valid = 0.0
        self.good_lines = 0
        self.bad_lines = 0
        self.last_raw = ""
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.is_set():
            try:
                raw = self._serial.readline()
            except self._serial_module.SerialException:
                time.sleep(0.05)
                continue
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line:
                continue
            parsed = self._parse(line)
            with self._lock:
                self.last_raw = line
                if parsed is None:
                    self.bad_lines += 1
                else:
                    self.good_lines += 1
                    self._accel, self._brake, self._steer = parsed
                    self._last_valid = time.monotonic()

    @staticmethod
    def _parse(line):
        parts = [part.strip() for part in line.split(",")]
        if len(parts) not in (2, 3):
            return None
        try:
            values = [float(part) for part in parts]
        except ValueError:
            return None
        accel, brake = values[0], values[1]
        if not (0.0 <= accel <= 100.0 and 0.0 <= brake <= 100.0):
            return None
        steer = None
        if len(values) == 3:
            if not -100.0 <= values[2] <= 100.0:
                return None
            steer = values[2]
        return accel, brake, steer

    def read(self):
        """Returns (valid, accel_pct, brake_pct, steer_pct or None)."""
        with self._lock:
            valid = time.monotonic() - self._last_valid <= SERIAL_TIMEOUT_SECONDS
            return valid, self._accel, self._brake, self._steer

    def status(self):
        with self._lock:
            return "%s  ok=%d bad=%d  last=%r" % (
                self.name, self.good_lines, self.bad_lines, self.last_raw[:32])

    def handle_event(self, event):
        pass

    def wait_for_data(self, seconds):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if self.read()[0]:
                return True
            time.sleep(0.05)
        return False

    def close(self):
        self._stop.set()
        self._thread.join(timeout=1.0)
        if self._serial.is_open:
            self._serial.close()


class JoystickPedals(object):
    """Reads pedals that show up as a USB joystick, e.g. the Blue Pill HID firmware
    (X = accelerator, Y = brake, 0 at rest)."""

    def __init__(self, joystick, gas_axis, brake_axis, deadzone):
        self.name = "joystick %s" % joystick.get_name()
        self._joystick = joystick
        self._guid = joystick.get_guid()
        self._gas_axis = gas_axis
        self._brake_axis = brake_axis
        self._deadzone = deadzone
        print("Keep both pedals released for rest calibration...")
        self._gas_rest = sample_axis(joystick, gas_axis)
        self._brake_rest = sample_axis(joystick, brake_axis)
        print("Gas rest: %.3f  Brake rest: %.3f" % (self._gas_rest, self._brake_rest))
        for label, rest in (("Gas", self._gas_rest), ("Brake", self._brake_rest)):
            if abs(abs(rest) - 1.0) > 0.1:
                print("WARNING: %s axis rests at %.2f, expected -1 (Blue Pill) or +1. "
                      "Was the pedal pressed during calibration?" % (label, rest))

    def handle_event(self, event):
        """Fails safe on unplug, and reattaches when the same device is plugged back in."""
        if event.type == pygame.JOYDEVICEREMOVED:
            if self._joystick is not None and event.instance_id == self._joystick.get_instance_id():
                self._joystick = None
                print("Pedals unplugged - holding full brake until they are back.")
        elif event.type == pygame.JOYDEVICEADDED and self._joystick is None:
            joystick = pygame.joystick.Joystick(event.device_index)
            if joystick.get_guid() == self._guid:
                joystick.init()
                self._joystick = joystick
                print("Pedals reconnected.")

    def read(self):
        if self._joystick is None:
            return False, 0.0, 0.0, None
        accel = pedal_from_axis(self._joystick.get_axis(self._gas_axis), self._gas_rest, self._deadzone)
        brake = pedal_from_axis(self._joystick.get_axis(self._brake_axis), self._brake_rest, self._deadzone)
        return True, accel * 100.0, brake * 100.0, None

    def status(self):
        if self._joystick is None:
            return "%s  UNPLUGGED" % self.name
        return "%s  raw gas=%+.3f brake=%+.3f" % (
            self.name,
            self._joystick.get_axis(self._gas_axis),
            self._joystick.get_axis(self._brake_axis))

    def close(self):
        pass


def find_pedal_joystick(joysticks):
    """Prefers the Blue Pill, otherwise the first joystick that is not a steering wheel."""
    for index, joystick in enumerate(joysticks):
        if joystick.get_guid()[8:12] == BLUEPILL_GUID_VID:
            return index
    for index, joystick in enumerate(joysticks):
        if not is_wheel(joystick):
            return index
    return None


# ==============================================================================
# -- Steering inputs -----------------------------------------------------------
# ==============================================================================


class KeyboardSteering(object):
    """Ramps steering toward full lock while A/D is held, and back to center on release."""

    name = "keyboard"

    def __init__(self):
        self._value = 0.0

    def read(self, keys, dt, arduino_steer):
        target = 0.0
        if keys[pygame.K_a] or keys[pygame.K_LEFT]:
            target -= KEYBOARD_MAX_STEER
        if keys[pygame.K_d] or keys[pygame.K_RIGHT]:
            target += KEYBOARD_MAX_STEER
        rate = 1.5 if target != 0.0 else 3.0
        step = rate * dt
        self._value += clamp(target - self._value, -step, step)
        return self._value, self._value


class WheelSteering(object):
    def __init__(self, joystick, axis, gain, invert):
        self.name = "wheel %s" % joystick.get_name()
        self._joystick = joystick
        self._axis = axis
        self._gain = gain
        self._invert = invert

    def read(self, keys, dt, arduino_steer):
        raw = self._joystick.get_axis(self._axis)
        if self._invert:
            raw = -raw
        return raw, clamp(raw * self._gain, -1.0, 1.0)


class ArduinoSteering(object):
    name = "arduino"

    def __init__(self, gain):
        self._gain = gain

    def read(self, keys, dt, arduino_steer):
        if arduino_steer is None:
            return "", 0.0
        return arduino_steer, clamp(arduino_steer / 100.0 * self._gain, -1.0, 1.0)


def is_wheel(joystick):
    name = joystick.get_name().lower()
    return any(hint in name for hint in WHEEL_NAME_HINTS)


def make_steering(args, joysticks):
    mode = args.steer
    wheel_index = args.wheel_joystick
    if wheel_index is None:
        candidates = [i for i, js in enumerate(joysticks)
                      if is_wheel(js) and not (args.pedals == "joystick" and i == args.pedal_joystick)]
        wheel_index = candidates[0] if candidates else None

    if mode == "auto":
        mode = "wheel" if wheel_index is not None else "keyboard"

    if mode == "wheel":
        if wheel_index is None or wheel_index >= len(joysticks):
            raise RuntimeError("--steer wheel: no steering wheel found, pass --wheel-joystick N")
        return WheelSteering(joysticks[wheel_index], args.steer_axis, args.steer_gain, args.invert_steer)
    if mode == "arduino":
        if args.pedals != "serial":
            raise RuntimeError("--steer arduino requires --pedals serial")
        return ArduinoSteering(args.steer_gain)
    return KeyboardSteering()


# ==============================================================================
# -- Sensor plumbing -----------------------------------------------------------
# ==============================================================================


class FrameQueue(object):
    """Buffers per-tick sensor output so it can be matched to a simulation frame."""

    def __init__(self, sensor):
        self.sensor = sensor
        self._queue = queue.Queue()
        self._pending = None
        sensor.listen(self._queue.put)

    def get(self, frame):
        """Returns the data for `frame`, or None if it did not arrive in time."""
        deadline = time.monotonic() + SENSOR_TIMEOUT_SECONDS
        while True:
            data, self._pending = self._pending, None
            if data is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return None
                try:
                    data = self._queue.get(timeout=remaining)
                except queue.Empty:
                    return None
            if data.frame == frame:
                return data
            if data.frame > frame:
                self._pending = data
                return None


class EventSensor(object):
    """Collects collision / lane invasion events until they are drained."""

    def __init__(self, sensor):
        self.sensor = sensor
        self._lock = threading.Lock()
        self._events = []
        sensor.listen(self._on_event)

    def _on_event(self, event):
        with self._lock:
            self._events.append(event)

    def drain(self, frame):
        with self._lock:
            ready = [e for e in self._events if e.frame <= frame]
            self._events = [e for e in self._events if e.frame > frame]
        return ready


class ImageWriter(object):
    """Encodes and saves images on worker threads so the drive loop never waits on disk."""

    def __init__(self, workers=6):
        # Bound memory; slow storage delays simulation instead of dropping images.
        self._queue = queue.Queue(maxsize=90)
        self._lock = threading.Lock()
        self.written = 0
        self.errors = 0
        self._threads = [threading.Thread(target=self._run, daemon=True) for _ in range(workers)]
        for thread in self._threads:
            thread.start()

    @property
    def backlog(self):
        return self._queue.qsize()

    def submit(self, image, path, encoding, size=None):
        self._queue.put((image, path, encoding, size))

    def _run(self):
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                return
            image, path, encoding, size = item
            try:
                if size is not None:
                    from PIL import Image
                    pixels = Image.frombytes("RGBA", (image.width, image.height),
                                             bytes(image.raw_data), "raw", "BGRA").convert("RGB")
                    pixels.resize(size, Image.Resampling.BOX).save(path)
                elif encoding == "jpg":
                    surface = pygame.image.frombuffer(
                        bytes(image.raw_data), (image.width, image.height), "BGRA")
                    pygame.image.save(surface, path)
                else:
                    # Low PNG compression is still lossless, but much cheaper at 720p.
                    # Preserve raw RGB values, including semantic/depth encodings.
                    from PIL import Image
                    pixels = Image.frombytes("RGBA", (image.width, image.height),
                                             bytes(image.raw_data), "raw", "BGRA")
                    pixels.convert("RGB").save(path, compress_level=1)
                with self._lock:
                    self.written += 1
            except Exception as exc:
                with self._lock:
                    self.errors += 1
                    if self.errors <= 5:
                        print("Image save error:", path, exc)
            finally:
                self._queue.task_done()

    def close(self):
        self._queue.join()
        for _ in self._threads:
            self._queue.put(None)
        for thread in self._threads:
            thread.join(timeout=2.0)


# ==============================================================================
# -- Route commands ------------------------------------------------------------
# ==============================================================================


class RouteCommander(object):
    """Plans routes between spawn points and reports the upcoming navigation command."""

    def __init__(self, carla_map, rng):
        self._planner = GlobalRoutePlanner(carla_map, ROUTE_RESOLUTION)
        self._spawn_points = carla_map.get_spawn_points()
        self._rng = rng
        self._route = []
        self._index = 0
        self.route_id = 0

    def new_route(self, start):
        self._route = []
        for _ in range(30):
            destination = self._rng.choice(self._spawn_points).location
            if destination.distance(start) < ROUTE_MIN_LENGTH:
                continue
            route = self._planner.trace_route(start, destination)
            if len(route) > 10:
                self._route = route
                self._index = 0
                self.route_id += 1
                return True
        return False

    def update(self, location):
        if not self._route:
            return None
        window = self._route[self._index:self._index + 40]
        distances = [wp.transform.location.distance(location) for wp, _ in window]
        best = min(range(len(distances)), key=distances.__getitem__)
        self._index += best

        next_command = RoadOption.LANEFOLLOW
        next_distance = None
        previous = self._route[self._index][0].transform.location
        forward = self._route[self._index][0].transform.get_forward_vector()
        travelled = ((previous.x - location.x) * forward.x
                     + (previous.y - location.y) * forward.y)
        for wp, option in self._route[self._index:]:
            travelled += wp.transform.location.distance(previous)
            previous = wp.transform.location
            if option not in (RoadOption.LANEFOLLOW, RoadOption.VOID):
                next_command = option
                next_distance = max(0.0, travelled)
                break
            if travelled > ROUTE_LOOKAHEAD:
                break

        return {
            "route_id": self.route_id,
            "route_option": self._route[self._index][1].name,
            "next_command": next_command.name,
            "next_command_dist_m": next_distance,
            "off_route": distances[best] > OFF_ROUTE_DISTANCE,
            "goal_distance_m": location.distance(self._route[-1][0].transform.location),
            "finished": (self._index >= len(self._route) - 3
                         and location.distance(self._route[-1][0].transform.location) <= 5.0),
        }

    def preview(self):
        return [wp.transform.location for wp, _ in self._route[self._index:self._index + 42]]


COMMAND_TEXT = {
    "LEFT": "TURN LEFT",
    "RIGHT": "TURN RIGHT",
    "STRAIGHT": "GO STRAIGHT",
    "CHANGELANELEFT": "CHANGE LANE LEFT",
    "CHANGELANERIGHT": "CHANGE LANE RIGHT",
}


# ==============================================================================
# -- Traffic -------------------------------------------------------------------
# ==============================================================================


class Traffic(object):
    """Background vehicles on Traffic Manager autopilot plus AI pedestrians."""

    def __init__(self, client, world, traffic_manager, rng):
        self._client = client
        self._world = world
        self._tm = traffic_manager
        self._rng = rng
        self.vehicle_ids = []
        self.walker_ids = []
        self._controllers = []

    def spawn_vehicles(self, count, keep_clear):
        if count <= 0:
            return
        library = self._world.get_blueprint_library()
        blueprints = [bp for bp in library.filter("vehicle.*")
                      if not bp.has_attribute("number_of_wheels")
                      or int(bp.get_attribute("number_of_wheels")) == 4]
        spawn_points = [sp for sp in self._world.get_map().get_spawn_points()
                        if sp.location.distance(keep_clear) > 15.0]
        self._rng.shuffle(spawn_points)

        batch = []
        for spawn_point in spawn_points[:count]:
            bp = self._rng.choice(blueprints)
            if bp.has_attribute("color"):
                bp.set_attribute("color", self._rng.choice(bp.get_attribute("color").recommended_values))
            bp.set_attribute("role_name", "autopilot")
            batch.append(carla.command.SpawnActor(bp, spawn_point).then(
                carla.command.SetAutopilot(carla.command.FutureActor, True, self._tm.get_port())))
        for response in self._client.apply_batch_sync(batch, True):
            if not response.error:
                self.vehicle_ids.append(response.actor_id)

    def spawn_walkers(self, count, cross_factor):
        if count <= 0:
            return
        library = self._world.get_blueprint_library()
        blueprints = library.filter("walker.pedestrian.*")

        batch, speeds = [], []
        for _ in range(count):
            location = self._world.get_random_location_from_navigation()
            if location is None:
                continue
            bp = self._rng.choice(blueprints)
            if bp.has_attribute("is_invincible"):
                bp.set_attribute("is_invincible", "false")
            speed = 1.4
            if bp.has_attribute("speed"):
                speed = float(bp.get_attribute("speed").recommended_values[1])
            batch.append(carla.command.SpawnActor(bp, carla.Transform(location)))
            speeds.append(speed)

        walkers = []
        for response, speed in zip(self._client.apply_batch_sync(batch, True), speeds):
            if not response.error:
                walkers.append((response.actor_id, speed))
        self.walker_ids = [walker_id for walker_id, _ in walkers]

        controller_bp = library.find("controller.ai.walker")
        batch = [carla.command.SpawnActor(controller_bp, carla.Transform(), walker_id)
                 for walker_id, _ in walkers]
        for response, (_, speed) in zip(self._client.apply_batch_sync(batch, True), walkers):
            if not response.error:
                self._controllers.append((response.actor_id, speed))
        self._world.set_pedestrians_cross_factor(cross_factor)

    def start_walkers(self):
        """Must be called after one world.tick() so the controllers exist on the server."""
        for controller_id, speed in self._controllers:
            controller = self._world.get_actor(controller_id)
            if controller is None:
                continue
            controller.start()
            controller.go_to_location(self._world.get_random_location_from_navigation())
            controller.set_max_speed(speed)

    def destroy(self):
        for controller_id, _ in self._controllers:
            controller = self._world.get_actor(controller_id)
            if controller is not None:
                controller.stop()
        ids = [c for c, _ in self._controllers] + self.walker_ids + self.vehicle_ids
        self._client.apply_batch([carla.command.DestroyActor(x) for x in ids])


# ==============================================================================
# -- Scene queries -------------------------------------------------------------
# ==============================================================================


def pick_spawn_point(world, rng, ego_id=None):
    """A random spawn point that is not blocked by another vehicle."""
    points = list(world.get_map().get_spawn_points())
    if not points:
        raise RuntimeError("This map has no vehicle spawn points.")
    others = [a.get_location() for a in world.get_actors().filter("vehicle.*") if a.id != ego_id]
    rng.shuffle(points)
    for point in points:
        if all(point.location.distance(other) > 8.0 for other in others):
            return point
    return points[0]


def nearest_ahead(ego, ego_tf, actors, half_width):
    """Closest actor in a corridor in front of the ego. Approximate on curves."""
    forward = ego_tf.get_forward_vector()
    right = ego_tf.get_right_vector()
    best = None
    for actor in actors:
        if actor.id == ego.id:
            continue
        offset = actor.get_location() - ego_tf.location
        longitudinal = dot(offset, forward)
        if longitudinal <= 0.0 or longitudinal > LEAD_MAX_DISTANCE:
            continue
        if abs(dot(offset, right)) > half_width:
            continue
        if best is None or longitudinal < best[0]:
            best = (longitudinal, actor)
    if best is None:
        return None
    longitudinal, actor = best
    gap = max(0.0, longitudinal - ego.bounding_box.extent.x - actor.bounding_box.extent.x)
    return gap, actor


def lane_state(carla_map, transform):
    waypoint = carla_map.get_waypoint(
        transform.location, project_to_road=True, lane_type=carla.LaneType.Driving)
    if waypoint is None:
        return None, None, None
    lane_forward = waypoint.transform.get_forward_vector()
    offset = transform.location - waypoint.transform.location
    # Positive = right of lane center (CARLA's y axis points right).
    lateral = lane_forward.x * offset.y - lane_forward.y * offset.x
    heading = wrap_degrees(transform.rotation.yaw - waypoint.transform.rotation.yaw)
    return waypoint, lateral, heading


# ==============================================================================
# -- Display -------------------------------------------------------------------
# ==============================================================================


class Display(object):
    def __init__(self, width, height, fullscreen=False):
        flags = pygame.HWSURFACE | pygame.DOUBLEBUF
        if fullscreen:
            flags |= pygame.FULLSCREEN
            width, height = 0, 0  # Use the current desktop resolution.
        self.surface = pygame.display.set_mode((width, height), flags)
        pygame.display.set_caption("CARLA HIL Data Collector")
        self._font = pygame.font.SysFont("Consolas", 17)
        self._banner_font = pygame.font.SysFont("Consolas", 34, bold=True)
        self._camera = None

    def set_camera(self, image):
        frame = pygame.image.frombuffer(bytes(image.raw_data), (image.width, image.height), "BGRA")
        if frame.get_size() != self.surface.get_size():
            scale = min(self.surface.get_width() / frame.get_width(),
                        self.surface.get_height() / frame.get_height())
            size = tuple(round(dimension * scale) for dimension in frame.get_size())
            self._camera = pygame.transform.smoothscale(frame.convert(), size)
        else:
            self._camera = frame.convert()

    def render(self, lines, alerts, banner, route_preview, ego_transform):
        self.surface.fill((20, 24, 30))
        if self._camera is not None:
            self.surface.blit(self._camera, self._camera.get_rect(center=self.surface.get_rect().center))

        if route_preview:
            minimap = pygame.Surface((230, 230), pygame.SRCALPHA)
            minimap.fill((15, 22, 30, 205))
            origin = (115, 190)
            forward = ego_transform.get_forward_vector()
            right = ego_transform.get_right_vector()
            points = [origin]
            for point in route_preview:
                dx = point.x - ego_transform.location.x
                dy = point.y - ego_transform.location.y
                points.append((origin[0] + 2.2 * (dx * right.x + dy * right.y),
                               origin[1] - 2.2 * (dx * forward.x + dy * forward.y)))
            pygame.draw.lines(minimap, (74, 225, 168), False, points, 4)
            pygame.draw.polygon(minimap, (255, 255, 255), [(115, 181), (108, 198), (122, 198)])
            self.surface.blit(minimap, (self.surface.get_width() - 246, 16))

        panel = pygame.Surface((470, 22 * (len(lines) + len(alerts)) + 12))
        panel.set_alpha(150)
        self.surface.blit(panel, (0, 0))
        y = 6
        for text in lines:
            self.surface.blit(self._font.render(text, True, (240, 240, 240)), (10, y))
            y += 22
        for text in alerts:
            self.surface.blit(self._font.render(text, True, (255, 90, 90)), (10, y))
            y += 22

        if banner:
            label = self._banner_font.render(banner, True, (255, 220, 60))
            x = (self.surface.get_width() - label.get_width()) // 2
            backdrop = pygame.Surface((label.get_width() + 24, label.get_height() + 12))
            backdrop.set_alpha(160)
            self.surface.blit(backdrop, (x - 12, 14))
            self.surface.blit(label, (x, 20))
        pygame.display.flip()


# ==============================================================================
# -- Main ----------------------------------------------------------------------
# ==============================================================================


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--tm-port", type=int, default=8000, help="Traffic Manager port")
    parser.add_argument("--town", default=None, help="load this map first, e.g. Town02")
    parser.add_argument("--lightweight-map", action="store_true", help="load only ground, buildings and walls on an _Opt map")
    parser.add_argument("--duration-seconds", type=float, default=0, help="save and stop after this much simulation time (0 = unlimited)")
    parser.add_argument("--hz", type=float, default=20.0, help="simulation and logging rate")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out", default=DATA_ROOT, help="dataset root folder")
    parser.add_argument("--gamepad", action="store_true", help="PS4/SDL controller: left stick, R2 throttle, L2 brake")
    parser.add_argument("--controller-index", type=int, default=None)
    parser.add_argument("--route-episode", action="store_true", help="collect one A-to-B episode, then stop")
    parser.add_argument("--episode-seconds", type=float, default=300.0, help="simulation-time limit for --route-episode")

    parser.add_argument("--pedals", choices=["joystick", "serial"], default="joystick",
                        help="joystick = Blue Pill USB HID, serial = Arduino text lines")
    parser.add_argument("--com-port", default="COM3")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--pedal-joystick", type=int, default=None,
                        help="joystick index for --pedals joystick (default: auto-detect the Blue Pill)")
    parser.add_argument("--gas-axis", type=int, default=0)
    parser.add_argument("--brake-axis", type=int, default=1)
    parser.add_argument("--pedal-deadzone", type=float, default=0.0,
                        help="extra deadzone on top of the firmware's own 2%%")
    parser.add_argument("--throttle-gamma", type=float, default=1.0,
                        help="< 1.0 makes the first part of pedal travel stronger")

    parser.add_argument("--steer", choices=["auto", "wheel", "keyboard", "arduino"], default="auto",
                        help="auto = a detected steering wheel, otherwise keyboard")
    parser.add_argument("--wheel-joystick", type=int, default=None)
    parser.add_argument("--steer-axis", type=int, default=0)
    parser.add_argument("--steer-gain", type=float, default=1.0)
    parser.add_argument("--invert-steer", action="store_true")

    parser.add_argument("--vehicle", default="vehicle.tesla.model3")
    parser.add_argument("--vehicles", type=int, default=30, help="background traffic vehicles")
    parser.add_argument("--walkers", type=int, default=20, help="pedestrians")
    parser.add_argument("--walker-cross", type=float, default=0.1,
                        help="fraction of pedestrians that cross roads (0..1)")
    parser.add_argument("--weather", default=None, help="preset name, e.g. ClearNoon, WetCloudySunset")

    parser.add_argument("--res", default="1280x720", help="window size")
    parser.add_argument("--fullscreen", action="store_true", help="use the full desktop display")
    parser.add_argument("--cockpit", action="store_true", help="mount the front camera at the driver's seat")
    parser.add_argument("--front-only", action="store_true", help="skip left and right RGB cameras")
    parser.add_argument("--cam-res", default="960x540", help="recorded camera size")
    parser.add_argument("--save-res", help="downsample saved RGB images to WIDTHxHEIGHT")
    parser.add_argument("--fov", type=float, default=110.0)
    parser.add_argument("--image-format", choices=["jpg", "png"], default="jpg")
    parser.add_argument("--ground-truth", action="store_true",
                        help="also record front semantic segmentation and depth")
    parser.add_argument("--no-recorder", action="store_true", help="do not write the CARLA recorder log")
    parser.add_argument("--no-spectator", action="store_true",
                        help="do not move the server window camera behind the ego")
    args = parser.parse_args()
    if args.hz <= 0 or args.episode_seconds <= 0:
        parser.error("--hz and --episode-seconds must be positive")
    return args


def main():
    args = parse_args()
    if args.gamepad:
        # Register device mappings before pygame initializes SDL controllers.
        from gamepad_input import GamepadInput
    width, height = [int(x) for x in args.res.split("x")]
    cam_width, cam_height = [int(x) for x in args.cam_res.split("x")]
    save_size = tuple(map(int, args.save_res.split("x"))) if args.save_res else None
    if save_size and (len(save_size) != 2 or not 0 < save_size[0] <= cam_width
                      or not 0 < save_size[1] <= cam_height
                      or save_size[0] * cam_height != save_size[1] * cam_width):
        raise ValueError("--save-res must fit the camera resolution and match its aspect ratio")
    fixed_delta = 1.0 / args.hz
    ticks_per_second = max(1, int(round(args.hz)))
    rng = random.Random(args.seed)

    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = os.path.join(args.out, session_id)
    csv_path = os.path.join(session_dir, "telemetry.csv")
    meta_path = os.path.join(session_dir, "meta.json")
    recorder_path = os.path.abspath(os.path.join(session_dir, "recording.log"))

    pygame.init()
    pygame.font.init()
    display = Display(width, height, args.fullscreen)

    pygame.joystick.init()
    joysticks = []
    for index in range(pygame.joystick.get_count()):
        joystick = pygame.joystick.Joystick(index)
        joystick.init()
        joysticks.append(joystick)
        print("Joystick %d: %s (%d axes)" % (index, joystick.get_name(), joystick.get_numaxes()))

    client = None
    world = None
    original_settings = None
    traffic_manager = None
    traffic = None
    ego = None
    sensor_actors = []
    writer = None
    csv_file = None
    pedals = None
    recorder_started = False
    rows = 0
    started_at = time.monotonic()
    meta = {}

    try:
        if args.gamepad:
            from gamepad_input import GamepadInput
            pedals = GamepadInput(args.controller_index)
        elif args.pedals == "serial":
            print("Opening Arduino:", args.com_port)
            pedals = SerialPedals(args.com_port, args.baud)
            if not pedals.wait_for_data(3.0):
                print("WARNING: no valid pedal line yet -", pedals.status())
                print("         Expected 'accel,brake' with values 0..100. The car is held on full brake until data arrives.")
        else:
            if args.pedal_joystick is None:
                args.pedal_joystick = find_pedal_joystick(joysticks)
            if args.pedal_joystick is None or args.pedal_joystick >= len(joysticks):
                raise RuntimeError(
                    "No pedal joystick found. Plug in the Blue Pill with your foot off the "
                    "brake (it tares the load cell at power-up), or use --pedals serial.")
            pedals = JoystickPedals(joysticks[args.pedal_joystick], args.gas_axis,
                                    args.brake_axis, args.pedal_deadzone)

        if args.gamepad:
            from gamepad_input import GamepadSteering
            steering = GamepadSteering()
        else:
            steering = make_steering(args, joysticks)
        print("Pedals:", pedals.name, "| Steering:", steering.name)

        client = carla.Client(args.host, args.port)
        client.set_timeout(60.0)
        if args.lightweight_map:
            if not args.town or not args.town.endswith("_Opt"):
                raise ValueError("--lightweight-map requires an _Opt town")
            world = client.load_world(args.town, True, carla.MapLayer(
                carla.MapLayer.Ground | carla.MapLayer.Buildings | carla.MapLayer.Walls))
        else:
            world = client.load_world(args.town) if args.town else client.get_world()
        client.set_timeout(20.0)
        carla_map = world.get_map()
        original_settings = world.get_settings()

        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = fixed_delta
        world.apply_settings(settings)

        traffic_manager = client.get_trafficmanager(args.tm_port)
        traffic_manager.set_synchronous_mode(True)
        if args.seed is not None:
            traffic_manager.set_random_device_seed(args.seed)
            world.set_pedestrians_seed(args.seed)

        weather_presets = find_weather_presets()
        weather_index = 0
        if args.weather:
            names = [preset[0] for preset in weather_presets]
            if args.weather not in names:
                raise RuntimeError("Unknown weather %r. Options: %s" % (args.weather, ", ".join(names)))
            weather_index = names.index(args.weather)
            world.set_weather(weather_presets[weather_index][1])
        weather_name = args.weather or "server default"

        # Ego vehicle.
        vehicle_bp = world.get_blueprint_library().find(args.vehicle)
        vehicle_bp.set_attribute("role_name", "hero")
        for _ in range(20):
            ego = world.try_spawn_actor(vehicle_bp, pick_spawn_point(world, rng))
            if ego is not None:
                break
        if ego is None:
            raise RuntimeError("Could not spawn the ego vehicle; spawn points look occupied.")

        # Cameras, all rendered every tick.
        library = world.get_blueprint_library()
        camera_defs = [(name, "sensor.camera.rgb", loc, rot, args.image_format)
                       for name, loc, rot in (CAMERA_RIG[:1] if args.front_only else CAMERA_RIG)]
        front_loc, front_rot = CAMERA_RIG[0][1:]
        if args.cockpit:
            front_loc = carla.Location(x=0.14, y=-0.32, z=1.24)
            front_rot = carla.Rotation(pitch=-4)
            camera_defs[0] = ("front", "sensor.camera.rgb", front_loc, front_rot, args.image_format)
        if args.ground_truth:
            camera_defs.append(("front_semantic", "sensor.camera.semantic_segmentation",
                                front_loc, front_rot, "png"))
            camera_defs.append(("front_depth", "sensor.camera.depth", front_loc, front_rot, "png"))

        cameras = []
        for name, sensor_type, location, rotation, encoding in camera_defs:
            bp = library.find(sensor_type)
            bp.set_attribute("image_size_x", str(cam_width))
            bp.set_attribute("image_size_y", str(cam_height))
            bp.set_attribute("fov", str(args.fov))
            transform = carla.Transform(location, rotation)
            actor = world.spawn_actor(bp, transform, attach_to=ego)
            sensor_actors.append(actor)
            os.makedirs(os.path.join(session_dir, "images", name), exist_ok=True)
            cameras.append({
                "name": name, "type": sensor_type, "encoding": encoding,
                "saved_size": save_size if sensor_type == "sensor.camera.rgb" else None,
                "transform": transform, "queue": FrameQueue(actor),
            })

        imu_actor = world.spawn_actor(library.find("sensor.other.imu"), carla.Transform(), attach_to=ego)
        collision_actor = world.spawn_actor(library.find("sensor.other.collision"), carla.Transform(), attach_to=ego)
        lane_actor = world.spawn_actor(library.find("sensor.other.lane_invasion"), carla.Transform(), attach_to=ego)
        sensor_actors.extend([imu_actor, collision_actor, lane_actor])
        imu_queue = FrameQueue(imu_actor)
        collision_sensor = EventSensor(collision_actor)
        lane_sensor = EventSensor(lane_actor)

        traffic = Traffic(client, world, traffic_manager, rng)
        traffic.spawn_vehicles(args.vehicles, ego.get_location())
        traffic.spawn_walkers(args.walkers, args.walker_cross)
        world.tick()
        traffic.start_walkers()
        print("Traffic: %d vehicles, %d pedestrians" % (len(traffic.vehicle_ids), len(traffic.walker_ids)))

        route = None
        if GlobalRoutePlanner is None:
            print("Route commands disabled (%s). Install networkx in the project's .venv to enable them." % ROUTE_IMPORT_ERROR)
        else:
            route = RouteCommander(carla_map, rng)
            route.new_route(ego.get_location())
        if args.route_episode and (route is None or not route._route):
            raise RuntimeError("A-to-B collection requires a valid planned route; check route dependencies/map.")

        if not args.no_recorder:
            client.start_recorder(recorder_path, True)
            recorder_started = True

        writer = ImageWriter()
        csv_columns = CSV_COLUMNS + ["%s_image" % cam["name"] for cam in cameras]
        csv_file = open(csv_path, "w", newline="")
        csv_writer = csv.DictWriter(csv_file, fieldnames=csv_columns)
        csv_writer.writeheader()

        meta = {
            "session_id": session_id,
            "created": datetime.now().isoformat(),
            "carla_client_version": client.get_client_version(),
            "carla_server_version": client.get_server_version(),
            "map": carla_map.name,
            "fixed_delta_seconds": fixed_delta,
            "hz": args.hz,
            "ego_blueprint": args.vehicle,
            "pedal_source": pedals.name,
            "steer_source": steering.name,
            "throttle_gamma": args.throttle_gamma,
            "traffic": {"vehicles": len(traffic.vehicle_ids), "walkers": len(traffic.walker_ids),
                        "walker_cross_factor": args.walker_cross},
            "recorder_file": recorder_path if recorder_started else None,
            "cameras": [{
                "name": cam["name"], "sensor": cam["type"], "encoding": cam["encoding"],
                "width": (cam["saved_size"] or (cam_width, cam_height))[0],
                "height": (cam["saved_size"] or (cam_width, cam_height))[1],
                "fov": args.fov,
                "intrinsics": camera_intrinsics(*(cam["saved_size"] or (cam_width, cam_height)), args.fov),
                "mount": transform_to_dict(cam["transform"]),
            } for cam in cameras],
            "csv_columns": csv_columns,
            "args": vars(args),
            "action_timing": "Images and state are post-action. For imitation, pair frame t observations with frame t+1 controls only across contiguous valid frames within one episode.",
            "episode_start": transform_to_dict(ego.get_transform()),
            "episode_goal": transform_to_dict(route._route[-1][0].transform) if route and route._route else None,
        }
        with open(meta_path, "w") as meta_file:
            json.dump(meta, meta_file, indent=2)

        print("\nData collection ready.")
        print("Session folder:", session_dir)
        print(__doc__.split("Keys:")[1].split("Arduino")[0])

        spectator = world.get_spectator()
        clock = pygame.time.Clock()
        logging_on = True
        flagged = False
        reverse = False
        episode_id = 0
        actor_cache = None
        last_collision = ""
        last_collision_until = 0.0
        missing_frames = 0
        episode_ticks = 0
        episode_end = ""

        while True:
            dt = clock.tick(args.hz) / 1000.0

            quit_requested = False
            for event in pygame.event.get():
                pedals.handle_event(event)
                if event.type == pygame.QUIT:
                    quit_requested = True
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        quit_requested = True
                    elif event.key == pygame.K_p:
                        logging_on = not logging_on
                    elif event.key == pygame.K_f:
                        flagged = not flagged
                    elif event.key == pygame.K_q:
                        reverse = not reverse
                    elif event.key == pygame.K_BACKSPACE:
                        if args.route_episode:
                            episode_end = "aborted"
                            quit_requested = True
                            continue
                        spawn_point = pick_spawn_point(world, rng, ego.id)
                        ego.set_target_velocity(carla.Vector3D())
                        ego.set_target_angular_velocity(carla.Vector3D())
                        ego.set_transform(spawn_point)
                        episode_id += 1
                        if route is not None:
                            route.new_route(spawn_point.location)
                    elif event.key == pygame.K_c:
                        weather_index = (weather_index + 1) % len(weather_presets)
                        world.set_weather(weather_presets[weather_index][1])
                        weather_name = weather_presets[weather_index][0]
                    elif event.key == pygame.K_n and route is not None:
                        if args.route_episode:
                            episode_end = "aborted"
                            quit_requested = True
                            continue
                        route.new_route(ego.get_location())
                        episode_id += 1
            if quit_requested:
                meta["episode_end"] = episode_end or "aborted"
                break

            # -- Inputs -> control ------------------------------------------------
            keys = pygame.key.get_pressed()
            pedal_valid, accel_pct, brake_pct, arduino_steer = pedals.read()
            steer_input, steer = steering.read(keys, dt, arduino_steer)
            if pedal_valid:
                throttle = clamp(accel_pct / 100.0, 0.0, 1.0) ** args.throttle_gamma
                brake = clamp(brake_pct / 100.0, 0.0, 1.0)
            else:
                throttle, brake = 0.0, 1.0
            hand_brake = bool(keys[pygame.K_SPACE])
            ego.apply_control(carla.VehicleControl(
                throttle=throttle, steer=steer, brake=brake,
                hand_brake=hand_brake, reverse=reverse))

            # -- Advance exactly one frame and gather its data --------------------
            frame = world.tick()
            snapshot = world.get_snapshot()
            images = {cam["name"]: cam["queue"].get(frame) for cam in cameras}
            imu = imu_queue.get(frame)
            collisions = collision_sensor.drain(frame)
            invasions = lane_sensor.drain(frame)
            if any(image is None for image in images.values()):
                missing_frames += 1

            ego_tf = ego.get_transform()
            ego_vel = ego.get_velocity()
            ego_ang = ego.get_angular_velocity()
            speed = ego_vel.length()
            gear = ego.get_control().gear

            if actor_cache is None or snapshot.frame % ticks_per_second == 0:
                actors = world.get_actors()
                actor_cache = (list(actors.filter("vehicle.*")), list(actors.filter("walker.pedestrian.*")))
            lead = nearest_ahead(ego, ego_tf, actor_cache[0], LEAD_HALF_WIDTH)
            pedestrian = nearest_ahead(ego, ego_tf, actor_cache[1], PEDESTRIAN_HALF_WIDTH)

            lead_fields = {}
            if lead is not None:
                gap, actor = lead
                forward = ego_tf.get_forward_vector()
                lead_speed = dot(actor.get_velocity(), forward)
                closing = dot(ego_vel, forward) - lead_speed
                lead_fields = {
                    "lead_actor_id": actor.id,
                    "lead_type": actor.type_id,
                    "lead_gap_m": gap,
                    "lead_speed_mps": lead_speed,
                    "lead_closing_mps": closing,
                    "lead_ttc_s": gap / closing if closing > 0.1 else "",
                }

            waypoint, lane_offset, heading_error = lane_state(carla_map, ego_tf)

            route_info = route.update(ego_tf.location) if route is not None else None
            episode_ticks += 1
            episode_end = ""
            if args.route_episode:
                if not pedal_valid:
                    episode_end = "input_disconnected"
                elif collisions:
                    episode_end = "collision"
                elif route_info and route_info["off_route"]:
                    episode_end = "off_route"
                elif route_info and route_info["finished"]:
                    episode_end = "success"
                elif episode_ticks * fixed_delta >= args.episode_seconds:
                    episode_end = "timeout"
            if args.duration_seconds > 0 and episode_ticks * fixed_delta >= args.duration_seconds:
                episode_end = episode_end or "duration_complete"

            collision_intensity = sum(e.normal_impulse.length() for e in collisions)
            collision_with = ";".join(sorted(set(e.other_actor.type_id for e in collisions)))
            if collisions:
                last_collision = collision_with
                last_collision_until = time.monotonic() + 2.0
            crossed = sorted(set(str(m.type) for e in invasions for m in e.crossed_lane_markings))

            if not args.no_spectator:
                spectator.set_transform(carla.Transform(
                    ego_tf.transform(carla.Location(x=-6.5, z=3.0)),
                    carla.Rotation(pitch=-12.0, yaw=ego_tf.rotation.yaw)))

            # -- Log ---------------------------------------------------------------
            if logging_on:
                row = {
                    "session_id": session_id,
                    "episode_id": episode_id,
                    "episode_end": episode_end,
                    "goal_distance_m": route_info["goal_distance_m"] if route_info else "",
                    "frame": frame,
                    "sim_time_s": snapshot.timestamp.elapsed_seconds,
                    "wall_time": datetime.now().isoformat(),
                    "pedal_valid": int(pedal_valid),
                    "accel_pct": accel_pct if pedal_valid else "",
                    "brake_pct": brake_pct if pedal_valid else "",
                    "steer_source": steering.name,
                    "steer_input": steer_input,
                    "throttle": throttle,
                    "brake": brake,
                    "steer": steer,
                    "hand_brake": int(hand_brake),
                    "reverse": int(reverse),
                    "gear": gear,
                    "speed_mps": speed,
                    "speed_limit_kmh": ego.get_speed_limit(),
                    "x": ego_tf.location.x,
                    "y": ego_tf.location.y,
                    "z": ego_tf.location.z,
                    "yaw": ego_tf.rotation.yaw,
                    "pitch": ego_tf.rotation.pitch,
                    "roll": ego_tf.rotation.roll,
                    "vel_x": ego_vel.x,
                    "vel_y": ego_vel.y,
                    "vel_z": ego_vel.z,
                    "ang_vel_x_degps": ego_ang.x,
                    "ang_vel_y_degps": ego_ang.y,
                    "ang_vel_z_degps": ego_ang.z,
                    "traffic_light_state": str(ego.get_traffic_light_state()),
                    "at_traffic_light": int(ego.is_at_traffic_light()),
                    "pedestrian_ahead_m": pedestrian[0] if pedestrian is not None else "",
                    "collision_count": len(collisions),
                    "collision_intensity": collision_intensity,
                    "collision_with": collision_with,
                    "lane_invasion": ";".join(crossed),
                    "weather": weather_name,
                    "driver_flag": int(flagged),
                }
                row.update(lead_fields)
                if imu is not None:
                    row.update({
                        "imu_accel_x": imu.accelerometer.x,
                        "imu_accel_y": imu.accelerometer.y,
                        "imu_accel_z": imu.accelerometer.z,
                        "imu_gyro_x_radps": imu.gyroscope.x,
                        "imu_gyro_y_radps": imu.gyroscope.y,
                        "imu_gyro_z_radps": imu.gyroscope.z,
                        "imu_compass_rad": imu.compass,
                    })
                if waypoint is not None:
                    row.update({
                        "road_id": waypoint.road_id,
                        "lane_id": waypoint.lane_id,
                        "is_junction": int(waypoint.is_junction),
                        "lane_width_m": waypoint.lane_width,
                        "lane_offset_m": lane_offset,
                        "heading_error_deg": heading_error,
                    })
                if route_info is not None:
                    row.update({
                        "route_id": route_info["route_id"],
                        "route_option": route_info["route_option"],
                        "next_command": route_info["next_command"],
                        "next_command_dist_m": route_info["next_command_dist_m"]
                        if route_info["next_command_dist_m"] is not None else "",
                        "off_route": int(route_info["off_route"]),
                    })
                for cam in cameras:
                    image = images[cam["name"]]
                    if image is None:
                        row["%s_image" % cam["name"]] = ""
                        continue
                    relative = "images/%s/%08d.%s" % (cam["name"], frame, cam["encoding"])
                    writer.submit(image, os.path.join(session_dir, relative), cam["encoding"],
                                  cam["saved_size"])
                    row["%s_image" % cam["name"]] = relative
                csv_writer.writerow(row)
                rows += 1
                if rows % ticks_per_second == 0:
                    csv_file.flush()

            # -- Display -----------------------------------------------------------
            if images.get("front") is not None:
                display.set_camera(images["front"])

            banner = ""
            if route_info is not None:
                command = route_info["next_command"]
                distance = route_info["next_command_dist_m"]
                if route_info["off_route"]:
                    banner = "OFF ROUTE"
                elif command in COMMAND_TEXT:
                    banner = COMMAND_TEXT[command]
                    if distance > 4:
                        banner += " in %.0f m" % distance
            lines = [
                "LOGGING  rows=%d  episode=%d" % (rows, episode_id) if logging_on
                else "LOGGING PAUSED (P to resume)",
                "Frame %d   sim %.1fs   %.0f/%.0f Hz" % (frame, snapshot.timestamp.elapsed_seconds,
                                                         clock.get_fps(), args.hz),
                "Accel %5.1f%%  Brake %5.1f%%  Steer %+.2f" % (accel_pct, brake_pct, steer),
                "Speed %5.1f km/h  limit %3.0f  gear %s%s" % (
                    speed * 3.6, ego.get_speed_limit(), gear, "  REVERSE" if reverse else ""),
                "Light %s   Lead %s" % (
                    ego.get_traffic_light_state(),
                    "%.1f m" % lead[0] if lead is not None else "-"),
                "Weather %s   Images queued %d" % (weather_name, writer.backlog),
                "Pedals: %s" % pedals.status(),
                "Steering: %s" % steering.name,
            ]
            alerts = []
            if not pedal_valid:
                alerts.append("PEDALS NOT CONNECTED - holding full brake")
            if flagged:
                alerts.append("FLAGGED AS BAD - these frames will be dropped (F to clear)")
            if route is None:
                alerts.append("No route commands (install networkx)")
            if writer.backlog > 300:
                alerts.append("Disk too slow: image backlog growing")
            if missing_frames:
                alerts.append("Frames with a missing camera image: %d" % missing_frames)
            if time.monotonic() < last_collision_until:
                alerts.append("COLLISION with %s" % last_collision)
            display.render(lines, alerts, banner, route.preview() if route else [], ego_tf)
            if episode_end:
                meta["episode_end"] = episode_end
                meta["episode_duration_s"] = episode_ticks * fixed_delta
                print("Episode ended:", episode_end)
                break
            if route_info and (route_info["finished"] or route_info["off_route"]):
                route.new_route(ego_tf.location)
                episode_id += 1

    finally:
        print("Stopping...")
        for actor in sensor_actors:
            try:
                actor.stop()
            except Exception:
                pass
        if writer is not None:
            print("Writing %d queued images..." % writer.backlog)
            writer.close()
        if recorder_started:
            client.stop_recorder()
        if world is not None and original_settings is not None:
            world.apply_settings(original_settings)
        if traffic_manager is not None:
            traffic_manager.set_synchronous_mode(False)
        for actor in sensor_actors:
            try:
                actor.destroy()
            except Exception:
                pass
        if traffic is not None:
            traffic.destroy()
        if ego is not None:
            try:
                ego.destroy()
            except Exception:
                pass
        if csv_file is not None:
            csv_file.close()
        if meta:
            meta["rows_logged"] = rows
            meta["wall_duration_s"] = time.monotonic() - started_at
            meta["images_written"] = writer.written if writer is not None else 0
            meta["image_errors"] = writer.errors if writer is not None else 0
            with open(meta_path, "w") as meta_file:
                json.dump(meta, meta_file, indent=2)
        if pedals is not None:
            pedals.close()
        pygame.quit()
        print("Collection stopped. Rows logged: %d" % rows)
        if meta:
            print("Session folder:", session_dir)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nCancelled by user.")
