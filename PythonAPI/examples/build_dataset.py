#!/usr/bin/env python

"""
Builds a training dataset from sessions recorded by collect_pedal_data.py.

    python build_dataset.py                                   # every session in pedal_dataset/
    python build_dataset.py --sessions 20261020_171500 20261020_174210
    python build_dataset.py --resize 320x180                  # also write smaller image copies

Steps:
    1. Load every session that has meta.json + telemetry.csv.
    2. Split each episode into continuous segments (a logging pause starts a new one).
    3. Add derived labels: longitudinal acceleration, jerk, pedal mode, future
       speed and future path waypoints in the ego frame.
    4. Drop frames that would teach a model the wrong thing (see DROP REASONS).
    5. Extract one row per brake application (reaction / pedal transfer time).
    6. Split train / val / test by 30 s chunks or by session, never by single
       frames, so neighbouring frames do not leak between splits.
    7. Write CSVs and stats.json (counts, distributions, train normalisation).

Output folder (default pedal_dataset/_built/<timestamp>):
    frames.csv         every kept frame with derived labels and its split
    train.csv / val.csv / test.csv
    brake_events.csv   one row per brake application
    stats.json         what was kept, dropped and why, plus feature mean/std
Image paths in the CSVs are relative to the output folder.

DROP REASONS:
    pedals_invalid    pedals disconnected (collector held full brake)
    driver_flagged    driver pressed F while recording
    settling          first --settle-seconds of a segment (after spawn / respawn)
    after_collision   from a collision until --post-collision-seconds later
    idle              standing still longer than --max-idle-seconds
    missing_image     a required camera image is missing on disk
"""

from __future__ import print_function

import argparse
import csv
import json
import math
import os
import random
import sys
from collections import Counter, OrderedDict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import numpy as np


DATA_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pedal_dataset")

TEXT_COLUMNS = {
    "session_id", "wall_time", "steer_source", "traffic_light_state",
    "route_option", "next_command", "lead_type", "collision_with",
    "lane_invasion", "weather", "episode_end",
}

PEDAL_THRESHOLD = 0.05
STATIONARY_SPEED = 0.1

# Numeric columns that get train-split mean / std in stats.json.
FEATURE_COLUMNS = [
    "speed_mps", "speed_limit_kmh", "throttle", "brake", "steer",
    "accel_pct", "brake_pct", "long_accel_mps2", "jerk_mps3",
    "imu_accel_x", "imu_accel_y", "imu_accel_z",
    "imu_gyro_x_radps", "imu_gyro_y_radps", "imu_gyro_z_radps",
    "lane_offset_m", "heading_error_deg", "next_command_dist_m",
    "lead_gap_m", "lead_speed_mps", "lead_closing_mps", "lead_ttc_s",
    "pedestrian_ahead_m",
]

BRAKE_EVENT_COLUMNS = [
    "session_id", "episode_id", "segment_id", "frame", "sim_time_s", "split",
    "trigger_guess", "speed_kmh", "peak_brake", "duration_s", "min_long_accel_mps2",
    "came_to_stop", "pedal_transfer_s", "light_reaction_s", "traffic_light_state",
    "lead_gap_m", "lead_closing_mps", "min_lead_ttc_before_s", "pedestrian_ahead_m",
    "weather",
]


# ==============================================================================
# -- Loading -------------------------------------------------------------------
# ==============================================================================


def parse_value(key, value):
    if key in TEXT_COLUMNS or key.endswith("_image"):
        return value
    if value is None or value == "":
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def load_session(session_dir):
    """Returns (meta, rows) or raises ValueError with the reason it was skipped."""
    meta_path = os.path.join(session_dir, "meta.json")
    csv_path = os.path.join(session_dir, "telemetry.csv")
    if not os.path.isfile(csv_path):
        raise ValueError("no telemetry.csv")
    if not os.path.isfile(meta_path):
        raise ValueError("no meta.json (recorded with the old collector)")
    with open(meta_path) as meta_file:
        meta = json.load(meta_file)

    rows = []
    with open(csv_path, newline="") as csv_file:
        for raw in csv.DictReader(csv_file):
            # A crash can leave a half-written last line.
            if None in raw or None in raw.values():
                continue
            rows.append({key: parse_value(key, value) for key, value in raw.items()})
    if not rows:
        raise ValueError("telemetry.csv has no rows")
    return meta, rows


def split_segments(rows):
    """Continuous runs of frames inside one episode."""
    rows = sorted(rows, key=lambda r: (r["episode_id"], r["frame"]))
    segments, current = [], []
    for row in rows:
        if current and (row["episode_id"] != current[-1]["episode_id"]
                        or row["frame"] != current[-1]["frame"] + 1):
            segments.append(current)
            current = []
        current.append(row)
    if current:
        segments.append(current)
    return segments


def column(segment, name):
    return np.array([np.nan if r.get(name) is None else float(r[name]) for r in segment])


# ==============================================================================
# -- Derived labels ------------------------------------------------------------
# ==============================================================================


def pedal_mode(row):
    if (row.get("brake") or 0.0) > PEDAL_THRESHOLD:
        return "brake"
    if (row.get("throttle") or 0.0) > PEDAL_THRESHOLD:
        return "throttle"
    return "coast"


def add_derived(segment, hz, waypoint_step_s, waypoint_count):
    n = len(segment)
    t = column(segment, "sim_time_s")
    speed = column(segment, "speed_mps")
    x, y, yaw = column(segment, "x"), column(segment, "y"), column(segment, "yaw")

    if n >= 3:
        accel = np.gradient(speed, t)
        jerk = np.gradient(accel, t)
    else:
        accel = jerk = np.full(n, np.nan)

    step = max(1, int(round(waypoint_step_s * hz)))
    for i, row in enumerate(segment):
        row["long_accel_mps2"] = accel[i]
        row["jerk_mps3"] = jerk[i]
        row["pedal_mode"] = pedal_mode(row)
        row["has_future"] = int(i + step * waypoint_count < n)
        cos_yaw, sin_yaw = math.cos(math.radians(yaw[i])), math.sin(math.radians(yaw[i]))
        for j in range(1, waypoint_count + 1):
            k = i + step * j
            if k < n:
                dx, dy = x[k] - x[i], y[k] - y[i]
                # Ego frame: +x forward, +y right (CARLA convention).
                row["wp%d_x" % j] = cos_yaw * dx + sin_yaw * dy
                row["wp%d_y" % j] = -sin_yaw * dx + cos_yaw * dy
                row["future_speed_%d" % j] = speed[k]
            else:
                row["wp%d_x" % j] = row["wp%d_y" % j] = row["future_speed_%d" % j] = None


# ==============================================================================
# -- Filtering -----------------------------------------------------------------
# ==============================================================================


def mark_drops(segment, session_dir, required_cameras, args):
    start_t = segment[0]["sim_time_s"]
    collision_until = -math.inf
    idle_since = None
    for row in segment:
        t = row["sim_time_s"]
        if row.get("collision_count"):
            collision_until = t + args.post_collision_seconds
        if (row.get("speed_mps") or 0.0) < STATIONARY_SPEED:
            idle_since = t if idle_since is None else idle_since
        else:
            idle_since = None

        reason = None
        if row.get("pedal_valid") != 1:
            reason = "pedals_invalid"
        elif row.get("driver_flag") == 1:
            reason = "driver_flagged"
        elif t - start_t < args.settle_seconds:
            reason = "settling"
        elif t <= collision_until:
            reason = "after_collision"
        elif (idle_since is not None and t - idle_since > args.max_idle_seconds
              and not (row.get('at_traffic_light') == 1 and row.get('traffic_light_state') in ('Red', 'Yellow'))
              and not (isinstance(row.get('lead_gap_m'), (int, float)) and row['lead_gap_m'] < 12
                       and isinstance(row.get('lead_speed_mps'), (int, float)) and row['lead_speed_mps'] < 2)):
            reason = "idle"
        else:
            for camera in required_cameras:
                relative = row.get("%s_image" % camera)
                if not relative or not os.path.isfile(os.path.join(session_dir, relative)):
                    reason = "missing_image"
                    break
        row["drop_reason"] = reason


# ==============================================================================
# -- Brake events --------------------------------------------------------------
# ==============================================================================


def find_brake_events(segment):
    """One record per continuous brake application with valid pedals."""
    events = []
    t = [r["sim_time_s"] for r in segment]
    i, n = 0, len(segment)
    while i < n:
        row = segment[i]
        if row.get("pedal_valid") != 1 or (row.get("brake") or 0.0) <= PEDAL_THRESHOLD:
            i += 1
            continue
        start = i
        while i < n and segment[i].get("pedal_valid") == 1 and (segment[i].get("brake") or 0.0) > PEDAL_THRESHOLD:
            i += 1
        end = i
        run = segment[start:end]
        onset = segment[start]

        pedal_transfer = None
        for j in range(start - 1, -1, -1):
            if t[start] - t[j] > 3.0:
                break
            if (segment[j].get("throttle") or 0.0) > PEDAL_THRESHOLD:
                pedal_transfer = t[start] - t[j]
                break

        light_reaction = None
        for j in range(start, 0, -1):
            if t[start] - t[j] > 5.0:
                break
            now, before = segment[j].get("traffic_light_state"), segment[j - 1].get("traffic_light_state")
            if segment[j].get("at_traffic_light") == 1 and now in ("Yellow", "Red") and before == "Green":
                light_reaction = t[start] - t[j]
                break

        ttc_window = [segment[j].get("lead_ttc_s") for j in range(start, -1, -1)
                      if t[start] - t[j] <= 3.0]
        ttc_window = [v for v in ttc_window if isinstance(v, (int, float))]
        min_ttc = min(ttc_window) if ttc_window else None

        pedestrian = onset.get("pedestrian_ahead_m")
        gap = onset.get("lead_gap_m")
        closing = onset.get("lead_closing_mps")
        if isinstance(pedestrian, (int, float)) and pedestrian < 15.0:
            trigger = "pedestrian"
        elif (min_ttc is not None and min_ttc < 4.0) or (
                isinstance(gap, (int, float)) and gap < 10.0 and (closing or 0.0) > 0.0):
            trigger = "lead_vehicle"
        elif light_reaction is not None or (
                onset.get("at_traffic_light") == 1 and onset.get("traffic_light_state") in ("Yellow", "Red")):
            trigger = "traffic_light"
        else:
            trigger = "other"

        accels = [r["long_accel_mps2"] for r in run if not np.isnan(r["long_accel_mps2"])]
        events.append({
            "session_id": onset["session_id"],
            "episode_id": onset["episode_id"],
            "segment_id": onset["segment_id"],
            "frame": onset["frame"],
            "sim_time_s": onset["sim_time_s"],
            "trigger_guess": trigger,
            "speed_kmh": (onset.get("speed_mps") or 0.0) * 3.6,
            "peak_brake": max(r["brake"] for r in run),
            "duration_s": t[end - 1] - t[start],
            "min_long_accel_mps2": min(accels) if accels else None,
            "came_to_stop": int(any((r.get("speed_mps") or 0.0) < STATIONARY_SPEED for r in run)),
            "pedal_transfer_s": pedal_transfer,
            "light_reaction_s": light_reaction,
            "traffic_light_state": onset.get("traffic_light_state"),
            "lead_gap_m": gap,
            "lead_closing_mps": closing,
            "min_lead_ttc_before_s": min_ttc,
            "pedestrian_ahead_m": pedestrian,
            "weather": onset.get("weather"),
        })
    return events


# ==============================================================================
# -- Splits and stats ----------------------------------------------------------
# ==============================================================================


def assign_splits(rows, ratios, split_by, chunk_seconds, seed):
    def key_of(row):
        if split_by == "session":
            return row["session_id"]
        if split_by == "episode":
            return "%s#%s" % (row["session_id"], row["episode_id"])
        return "%s#%d" % (row["segment_id"], int(row["segment_time_s"] // chunk_seconds))

    keys = sorted(set(key_of(r) for r in rows))
    random.Random(seed).shuffle(keys)
    n_val = int(round(len(keys) * ratios[1]))
    n_test = int(round(len(keys) * ratios[2]))
    if len(keys) >= 3:
        n_val = max(1, n_val) if ratios[1] > 0 else 0
        n_test = max(1, n_test) if ratios[2] > 0 else 0
    n_train = max(0, len(keys) - n_val - n_test)
    split_of = {}
    for index, key in enumerate(keys):
        split_of[key] = "train" if index < n_train else ("val" if index < n_train + n_val else "test")
    for row in rows:
        row["split_key"] = key_of(row)
        row["split"] = split_of[row["split_key"]]


def feature_stats(rows):
    stats = OrderedDict()
    for name in FEATURE_COLUMNS:
        values = np.array([r[name] for r in rows if isinstance(r.get(name), (int, float))
                           and not (isinstance(r[name], float) and math.isnan(r[name]))], dtype=float)
        stats[name] = {
            "mean": float(values.mean()) if values.size else None,
            "std": float(values.std()) if values.size else None,
            "missing_fraction": 1.0 - values.size / float(len(rows)) if rows else None,
        }
    return stats


def speed_histogram(rows):
    bins = [0, 10, 20, 30, 40, 50, 60, 80, 1000]
    counts = Counter()
    for row in rows:
        kmh = (row.get("speed_mps") or 0.0) * 3.6
        for low, high in zip(bins[:-1], bins[1:]):
            if low <= kmh < high:
                counts["%d-%d" % (low, high) if high < 1000 else "%d+" % low] += 1
                break
    return dict(counts)


# ==============================================================================
# -- Images --------------------------------------------------------------------
# ==============================================================================


def resize_image(job):
    source, destination, size, nearest = job
    if os.path.isfile(destination):
        return True
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame
    try:
        os.makedirs(os.path.dirname(destination), exist_ok=True)
        surface = pygame.image.load(source)
        # Nearest-neighbour keeps semantic labels and encoded depth valid.
        scale = pygame.transform.scale if nearest else pygame.transform.smoothscale
        pygame.image.save(scale(surface, size), destination)
        return True
    except Exception as exc:
        print("Resize failed:", source, exc)
        return False


# ==============================================================================
# -- Output --------------------------------------------------------------------
# ==============================================================================


def format_value(value):
    if value is None:
        return ""
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        return "%.6g" % value
    return value


def write_csv(path, rows, columns):
    with open(path, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns, restval="", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: format_value(row.get(key)) for key in columns})


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=DATA_ROOT, help="folder with recorded sessions")
    parser.add_argument("--sessions", nargs="*", default=None, help="session ids (default: all)")
    parser.add_argument("--out", default=None, help="output folder (default: <root>/_built/<timestamp>)")
    parser.add_argument("--cameras", nargs="*", default=["front"],
                        help="cameras every kept frame must have (default: front)")
    parser.add_argument("--settle-seconds", type=float, default=1.0)
    parser.add_argument("--post-collision-seconds", type=float, default=3.0)
    parser.add_argument("--max-idle-seconds", type=float, default=3.0)
    parser.add_argument("--waypoint-step", type=float, default=0.5, help="seconds between future waypoints")
    parser.add_argument("--waypoints", type=int, default=4, help="number of future waypoints")
    parser.add_argument("--split", type=float, nargs=3, default=[0.8, 0.1, 0.1], metavar=("TRAIN", "VAL", "TEST"))
    parser.add_argument("--split-by", choices=["chunk", "session", "episode"], default="chunk")
    parser.add_argument("--chunk-seconds", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resize", default=None, metavar="WxH",
                        help="write resized copies of all camera images into the output folder")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    return parser.parse_args()


def main():
    args = parse_args()
    if abs(sum(args.split) - 1.0) > 1e-6:
        sys.exit("--split must add up to 1.0")
    out_dir = args.out or os.path.join(args.root, "_built", datetime.now().strftime("%Y%m%d_%H%M%S"))
    resize = tuple(int(v) for v in args.resize.split("x")) if args.resize else None

    if args.sessions:
        names = args.sessions
    else:
        names = sorted(d for d in os.listdir(args.root)
                       if os.path.isdir(os.path.join(args.root, d)) and not d.startswith("_"))

    kept, events, used, skipped = [], [], [], {}
    drop_counts = Counter()
    hz_values = set()
    cameras = OrderedDict()
    total_frames = 0

    for name in names:
        session_dir = os.path.join(args.root, name)
        try:
            meta, rows = load_session(session_dir)
        except (ValueError, OSError) as exc:
            skipped[name] = str(exc)
            print("Skipping %s: %s" % (name, exc))
            continue
        hz = float(meta.get("hz") or 20.0)
        hz_values.add(hz)
        for camera in meta.get("cameras", []):
            cameras.setdefault(camera["name"], camera)
        missing = [c for c in args.cameras if "%s_image" % c not in rows[0]]
        if missing:
            skipped[name] = "no %s camera" % ", ".join(missing)
            print("Skipping %s: %s" % (name, skipped[name]))
            continue

        session_kept = 0
        for index, segment in enumerate(split_segments(rows)):
            segment_id = "%s:%s:%d" % (name, segment[0]["episode_id"], index)
            start_t = segment[0]["sim_time_s"]
            for row in segment:
                row["segment_id"] = segment_id
                row["segment_time_s"] = row["sim_time_s"] - start_t
                row["session_dir"] = session_dir
            add_derived(segment, hz, args.waypoint_step, args.waypoints)
            mark_drops(segment, session_dir, args.cameras, args)
            events.extend(find_brake_events(segment))
            for row in segment:
                total_frames += 1
                if row["drop_reason"]:
                    drop_counts[row["drop_reason"]] += 1
                else:
                    kept.append(row)
                    session_kept += 1
        used.append({"session_id": name, "frames": len(rows), "kept": session_kept,
                     "map": meta.get("map"), "pedal_source": meta.get("pedal_source"),
                     "steer_source": meta.get("steer_source")})
        print("%s: %d frames, %d kept" % (name, len(rows), session_kept))

    if not kept:
        sys.exit("No usable frames. Check the skip / drop reasons above.")
    if len(hz_values) > 1:
        print("WARNING: sessions were recorded at different rates: %s" % sorted(hz_values))
    hz = max(hz_values)

    if args.split_by == "session" and len(used) < 3:
        print("Only %d session(s); splitting by %d s chunks instead." % (len(used), args.chunk_seconds))
        args.split_by = "chunk"
    assign_splits(kept, args.split, args.split_by, args.chunk_seconds, args.seed)
    split_by_segment_time = {(r["segment_id"], r["frame"]): r["split"] for r in kept}
    for event in events:
        event["split"] = split_by_segment_time.get((event["segment_id"], event["frame"]), "dropped")

    os.makedirs(out_dir, exist_ok=True)
    image_columns = [c for c in cameras if any(r.get("%s_image" % c) for r in kept)]
    jobs = []
    for row in kept:
        for camera in image_columns:
            relative = row.get("%s_image" % camera)
            if not relative:
                continue
            source = os.path.join(row["session_dir"], relative)
            if resize:
                extension = os.path.splitext(relative)[1]
                destination = os.path.join(out_dir, "images", row["session_id"], camera,
                                           "%08d%s" % (row["frame"], extension))
                nearest = cameras[camera]["sensor"] != "sensor.camera.rgb"
                jobs.append((source, destination, resize, nearest))
                row["%s_image" % camera] = os.path.relpath(destination, out_dir).replace(os.sep, "/")
            else:
                row["%s_image" % camera] = os.path.relpath(source, out_dir).replace(os.sep, "/")

    if jobs:
        print("Resizing %d images to %dx%d with %d workers..." % (len(jobs), resize[0], resize[1], args.workers))
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            failures = sum(1 for ok in pool.map(resize_image, jobs, chunksize=64) if not ok)
        if failures:
            print("WARNING: %d images failed to resize" % failures)

    base_columns = OrderedDict()
    for row in kept:
        for key in row:
            base_columns.setdefault(key, None)
    internal = {"session_dir", "drop_reason", "split_key"}
    columns = [c for c in base_columns if c not in internal]

    write_csv(os.path.join(out_dir, "frames.csv"), kept, columns)
    split_counts = Counter(r["split"] for r in kept)
    for split in ("train", "val", "test"):
        write_csv(os.path.join(out_dir, "%s.csv" % split), [r for r in kept if r["split"] == split], columns)
    write_csv(os.path.join(out_dir, "brake_events.csv"), events, BRAKE_EVENT_COLUMNS)

    train_rows = [r for r in kept if r["split"] == "train"]
    stats = OrderedDict([
        ("created", datetime.now().isoformat()),
        ("source_root", os.path.abspath(args.root)),
        ("hz", hz),
        ("sessions_used", used),
        ("sessions_skipped", skipped),
        ("frames_total", total_frames),
        ("frames_kept", len(kept)),
        ("hours_kept", len(kept) / hz / 3600.0),
        ("dropped", dict(drop_counts)),
        ("split_by", args.split_by),
        ("splits", {s: {"frames": split_counts.get(s, 0), "hours": split_counts.get(s, 0) / hz / 3600.0}
                    for s in ("train", "val", "test")}),
        ("pedal_mode", dict(Counter(r["pedal_mode"] for r in kept))),
        ("speed_kmh", speed_histogram(kept)),
        ("traffic_light_state", dict(Counter(r.get("traffic_light_state") for r in kept))),
        ("next_command", dict(Counter(r.get("next_command") or "none" for r in kept))),
        ("weather", dict(Counter(r.get("weather") for r in kept))),
        ("brake_events", {"total": len(events),
                          "by_trigger": dict(Counter(e["trigger_guess"] for e in events))}),
        ("waypoints", {"count": args.waypoints, "step_s": args.waypoint_step,
                       "frame": "ego at t, +x forward, +y right, metres"}),
        ("cameras", {name: cameras[name] for name in image_columns}),
        ("image_size", list(resize) if resize else "original"),
        ("normalisation_train", feature_stats(train_rows)),
        ("columns", columns),
        ("args", vars(args)),
    ])
    with open(os.path.join(out_dir, "stats.json"), "w") as stats_file:
        json.dump(stats, stats_file, indent=2)

    print("\nDataset written to", out_dir)
    print("Kept %d of %d frames (%.2f h)" % (len(kept), total_frames, stats["hours_kept"]))
    for reason, count in drop_counts.most_common():
        print("  dropped %-16s %d" % (reason, count))
    print("Splits:", ", ".join("%s %d" % (s, split_counts.get(s, 0)) for s in ("train", "val", "test")))
    print("Pedal modes:", stats["pedal_mode"])
    print("Brake events:", stats["brake_events"]["total"], stats["brake_events"]["by_trigger"])


if __name__ == "__main__":
    main()
