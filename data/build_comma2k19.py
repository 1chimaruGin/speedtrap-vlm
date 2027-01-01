#!/usr/bin/env python3
"""Build driving questions from the raw comma2k19 dataset, in the same JSONL format as DriveLM-nuScenes.

    python data/build_comma2k19.py --limit 20             # labels for 20 segments, to look at (seconds)
    python data/build_comma2k19.py                        # labels for all 2,035 segments
    python data/build_comma2k19.py --extract --workers 8  # plus the keyframe images (ffmpeg, ~45 min)

comma2k19 (MIT, comma.ai) is 33 hours of commuting on California highways: 2,035 one-minute segments
from 178 drives, two cars (a Toyota RAV4 in Chunk_1-2, a Honda Civic in Chunk_3-10). Each segment
has the front camera (video.hevc, 1164x874 at 20 fps), CAN bus (speed, steering angle, radar tracks),
an IMU, GNSS and a fused pose per frame. It has no language labels, so the questions here are made from the signals.

A keyframe every 2 s, with at least 3 s of signals before and after it (about 28 per segment).
Questions about now and about the next 3 seconds:

    behavior (now)       What is the ego vehicle doing now?
                         "The ego vehicle is going straight. The ego vehicle is driving fast."
                         DriveLM's behavior form, so utils.metrics.BehaviorScorer scores it. Speed
                         classes are absolute, for highway driving (see SPEED_CLASSES_KMH).
    perception (now)     Is there a vehicle ahead of the ego vehicle in its lane?
                         "Yes, about 35 meters ahead." / "No."   (radar; the model never sees radar)
    prediction (next)    What will the ego vehicle do in the next 3 seconds?
                         "The ego vehicle will slow down and go straight."
    prediction (next)    How will the distance to the vehicle ahead change in the next 3 seconds?
                         "It will get smaller." / "It will stay about the same." / "It will get larger."

The CAN input has the same four fields and units as nuScenes (speed km/h, acceleration m/s²,
yaw rate rad/s from the pose, steering wheel angle rad, left positive), plus the same 3 s history, so the model
and data/dataset.py work unchanged. Splits are by drive: no drive has keyframes in both.

Outputs (under --out, default storage/comma2k19):
    train.jsonl, val.jsonl   one record per question (see data/build_dataset.py for the format)
    manifest.json            sources, settings, counts; image_root for the dataset
    frames/CAM_FRONT/<drive>/<segment>/<frame>.jpg   with --extract
"""
from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np

RAW = Path("/mnt/d/comma2k19")
CHUNKS = [f"Chunk_{i}" for i in range(1, 11)]  # only the raw chunks, nothing else in that folder
RAV4 = "b0c9d2329ad1606b"  # the dongle of the RAV4 drives; every other drive is the Civic
FPS = 20
KEYFRAME_EVERY_S = 2.0
HORIZON_S = 3.0  # "the next 3 seconds"
HISTORY_DT = [-3.0, -2.5, -2.0, -1.5, -1.0, -0.5]  # the same history as data/build_dataset.py --history
FRAME_SIZE = (640, 480)  # stored size (4:3 like the camera); the dataset resizes to its image_size
CAMERA = "CAM_FRONT"

# Absolute speed classes in km/h (upper bounds), in DriveLM's wording. nuScenes' classes are relative
# to slow city traffic and do not transfer; these are fixed and stated.
SPEED_CLASSES_KMH = [(1, "not moving"), (30, "driving slowly"), (60, "driving with normal speed"),
                     (100, "driving fast"), (math.inf, "driving very fast")]
# Steering class from the yaw rate (rad/s, left positive), DriveLM's wording
STRAIGHT_YAW, SLIGHT_YAW = 0.02, 0.08
# Next-3-seconds classes
SPEED_CHANGE_MS = 1.5  # m/s over 3 s (0.5 m/s² on average)
STOPPED_MS = 0.5
STRAIGHT_HEADING, SLIGHT_HEADING = 0.05, 0.25  # heading change over 3 s, rad (3° and 14°)
GAP_CHANGE_M = 2.0
# The vehicle ahead: the nearest radar track in the ego lane, moving or close
LANE_HALF_WIDTH_M, MAX_LEAD_M, STATIONARY_OK_M = 1.8, 80.0, 30.0

Q_BEHAVIOR_NOW = "What is the ego vehicle doing now?"
Q_LEAD_NOW = "Is there a vehicle ahead of the ego vehicle in its lane?"
Q_ACTION_NEXT = f"What will the ego vehicle do in the next {HORIZON_S:g} seconds?"
Q_GAP_NEXT = f"How will the distance to the vehicle ahead change in the next {HORIZON_S:g} seconds?"


# ---------------------------------------------------------------------------- signals
def load_signal(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    """processed_log/<...>/{t,value}: numpy files without an extension."""
    return np.load(folder / "t"), np.load(folder / "value")


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """Hamilton quaternions [w, x, y, z], shape (N, 4) -> rotation matrices (N, 3, 3)."""
    w, x, y, z = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def heading_from_pose(orientations: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Heading of the camera's forward axis, rad, counter-clockwise (left) positive, unwrapped.
    global_pose/frame_orientations rotate camera-frame vectors ([forward, right, down]) into ECEF;
    the heading is measured in the local north/east plane at frame_positions (ECEF, m)."""
    forward = quat_to_matrix(orientations)[:, :, 0]
    x, y, z = positions.T
    lon, lat = np.arctan2(y, x), np.arctan2(z, np.hypot(x, y))  # geocentric latitude: fine for a heading
    north = np.stack([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)], -1)
    east = np.stack([-np.sin(lon), np.cos(lon), np.zeros_like(lon)], -1)
    clockwise = np.arctan2((forward * east).sum(1), (forward * north).sum(1))  # compass heading
    return -np.unwrap(clockwise)


@dataclass
class Lead:
    distance: float  # m, forward
    address: int  # radar track slot


class Segment:
    """One minute of one drive: frame times, the pose and the CAN signals, on one clock (boot time, s)."""

    def __init__(self, path: Path):
        self.path = path
        self.drive, self.name = path.parent.name, path.name
        self.car = "RAV4" if self.drive.startswith(RAV4) else "Civic"
        self.frame_times = np.load(path / "global_pose/frame_times")
        log = path / "processed_log"
        self.t_speed, speed = load_signal(log / "CAN/speed")
        self.speed = speed.reshape(-1)  # m/s
        self.t_steer, self.steer_deg = load_signal(log / "CAN/steering_angle")
        self.steer_deg = self.steer_deg.reshape(-1)
        # Heading from the fused pose, not the IMU gyro: the gyro log is corrected by an online bias
        # estimate that is off by up to 0.06 rad/s in some drives (a parked car would be "turning").
        self.heading = heading_from_pose(np.load(path / "global_pose/frame_orientations"),
                                         np.load(path / "global_pose/frame_positions"))
        radar = log / "CAN/radar"
        self.t_radar, self.radar = None, None
        if (radar / "t").exists():
            t_radar, rows = load_signal(radar)
            order = np.argsort(t_radar, kind="stable")  # one row per track message; lookups need time order
            self.t_radar, self.radar = t_radar[order], rows[order]

    # signals at time t
    def speed_at(self, t: float) -> float:
        return float(np.interp(t, self.t_speed, self.speed))

    def accel_at(self, t: float) -> float:
        """From the change in CAN speed over 0.5 s: no gravity or pitch in it, unlike the IMU."""
        return (self.speed_at(t + 0.25) - self.speed_at(t - 0.25)) / 0.5

    def heading_at(self, t: float) -> float:
        return float(np.interp(t, self.frame_times, self.heading))

    def yaw_rate_at(self, t: float) -> float:
        """rad/s, left positive like nuScenes; averaged over 0.4 s (the pose is per frame, 20 Hz)."""
        return (self.heading_at(t + 0.2) - self.heading_at(t - 0.2)) / 0.4

    def steer_at(self, t: float) -> float:
        """Steering wheel angle, rad, left positive."""
        return math.radians(float(np.interp(t, self.t_steer, self.steer_deg)))

    def valid_range(self) -> tuple[float, float]:
        """Times with every signal available 3 s before and after."""
        start = max(self.t_speed[0], self.t_steer[0], self.frame_times[0]) + max(HORIZON_S, -HISTORY_DT[0])
        end = min(self.t_speed[-1], self.t_steer[-1], self.frame_times[-1]) - HORIZON_S
        return start, end

    # radar
    def tracks_at(self, t: float, window: float = 0.15) -> dict[int, np.ndarray]:
        """The newest row of each radar track slot in the last `window` seconds."""
        if self.t_radar is None:
            return {}
        lo, hi = np.searchsorted(self.t_radar, [t - window, t], side="right")
        return {int(row[5]): row for row in self.radar[lo:hi] if not np.isnan(row[0])}

    def lead_at(self, t: float) -> Lead | None:
        """The nearest track in the ego lane, with the lane bent by the current turn (lateral offset of
        the path at distance d is curvature * d² / 2). Tracks that are not moving count only when close
        or when the ego vehicle is nearly stopped: far stationary returns are mostly signs and bridges."""
        v = self.speed_at(t)
        curvature = self.yaw_rate_at(t) / v if v > 2 else 0.0
        best = None
        for address, (d, left, v_rel, *_rest) in self.tracks_at(t).items():
            if not 2 < d < MAX_LEAD_M or abs(left - curvature * d * d / 2) > LANE_HALF_WIDTH_M:
                continue
            moving = v + v_rel > 1.0
            if not (moving or d < STATIONARY_OK_M or v < 3.0):
                continue
            if best is None or d < best.distance:
                best = Lead(float(d), address)
        return best

    def same_track_at(self, lead: Lead, t0: float, t1: float) -> float | None:
        """The lead track's distance at t1, if the same slot kept the same object (no new_track) until then."""
        if self.t_radar is None:
            return None
        lo, hi = np.searchsorted(self.t_radar, [t0, t1], side="right")
        rows = self.radar[lo:hi]
        rows = rows[rows[:, 5] == lead.address]
        if len(rows) == 0 or rows[:, 6].any() or np.isnan(rows[-1, 0]):
            return None
        return float(rows[-1, 0])


# ---------------------------------------------------------------------------- answers
def speed_class(kmh: float) -> str:
    return next(name for bound, name in SPEED_CLASSES_KMH if kmh < bound)


def steer_class(yaw_rate: float) -> str:
    side = "left" if yaw_rate > 0 else "right"
    if abs(yaw_rate) < STRAIGHT_YAW:
        return "going straight"
    return f"slightly steering to the {side}" if abs(yaw_rate) < SLIGHT_YAW else f"steering to the {side}"


def behavior_now(seg: Segment, t: float) -> str:
    return (f"The ego vehicle is {steer_class(seg.yaw_rate_at(t))}. "
            f"The ego vehicle is {speed_class(seg.speed_at(t) * 3.6)}.")


def action_next(seg: Segment, t: float) -> str:
    v0, v1 = seg.speed_at(t), seg.speed_at(t + HORIZON_S)
    if v0 < STOPPED_MS and v1 < STOPPED_MS:
        speed = "stay stopped"
    elif v1 < STOPPED_MS:
        speed = "come to a stop"
    elif v0 < STOPPED_MS:
        speed = "start moving"
    elif v1 - v0 < -SPEED_CHANGE_MS:
        speed = "slow down"
    elif v1 - v0 > SPEED_CHANGE_MS:
        speed = "speed up"
    else:
        speed = "keep its speed"
    turn = seg.heading_at(t + HORIZON_S) - seg.heading_at(t)
    side = "left" if turn > 0 else "right"
    if abs(turn) < STRAIGHT_HEADING:
        steer = "go straight"
    else:
        steer = f"turn slightly {side}" if abs(turn) < SLIGHT_HEADING else f"turn {side}"
    return f"The ego vehicle will {speed} and {steer}."


def lead_now(lead: Lead | None) -> str:
    return "No." if lead is None else f"Yes, about {max(5, round(lead.distance / 5) * 5)} meters ahead."


def gap_next(d0: float, d1: float) -> str:
    if d1 - d0 < -GAP_CHANGE_M:
        return "It will get smaller."
    return "It will get larger." if d1 - d0 > GAP_CHANGE_M else "It will stay about the same."


def can_values(seg: Segment, t: float) -> dict:
    """The four nuScenes CAN fields and the 3 s history, in the same units."""
    r = lambda x, n: round(float(x), n)
    return {"speed_kmh": r(seg.speed_at(t) * 3.6, 3), "accel": r(seg.accel_at(t), 4),
            "yaw_rate": r(seg.yaw_rate_at(t), 5), "steer": r(seg.steer_at(t), 5),
            "history": {"dt": HISTORY_DT,
                        "speed_kmh": [r(seg.speed_at(t + dt) * 3.6, 3) for dt in HISTORY_DT],
                        "accel": [r(seg.accel_at(t + dt), 4) for dt in HISTORY_DT]}}


# ---------------------------------------------------------------------------- records
def keyframes(seg: Segment) -> list[int]:
    """Frame indices every KEYFRAME_EVERY_S seconds inside the segment's valid range."""
    start, end = seg.valid_range()
    n = min(len(seg.frame_times), 60 * FPS + 1)
    step = round(KEYFRAME_EVERY_S * FPS)
    first = int(np.searchsorted(seg.frame_times[:n], start))
    return [k for k in range(first, n, step) if seg.frame_times[k] <= end]


def image_path(seg: Segment, frame: int) -> str:
    return f"{CAMERA}/{seg.drive}/{seg.name}/{frame:04d}.jpg"


def segment_records(seg: Segment) -> list[dict]:
    """Every question on every keyframe of the segment."""
    out = []
    for frame in keyframes(seg):
        t = float(seg.frame_times[frame])
        qa = [("behavior", "now", Q_BEHAVIOR_NOW, behavior_now(seg, t)),
              ("prediction", "next", Q_ACTION_NEXT, action_next(seg, t))]
        if seg.t_radar is not None:
            lead = seg.lead_at(t)
            qa.append(("perception", "now", Q_LEAD_NOW, lead_now(lead)))
            d1 = seg.same_track_at(lead, t, t + HORIZON_S) if lead else None
            if d1 is not None:
                qa.append(("prediction", "next", Q_GAP_NEXT, gap_next(lead.distance, d1)))
        keyframe = f"{seg.drive}--{seg.name}--{frame:04d}"
        can = can_values(seg, t)
        for i, (category, when, q, a) in enumerate(qa):
            out.append({"id": f"{keyframe}_{i}", "images": [image_path(seg, frame)], "can": can,
                        "texts": [{"user": q, "assistant": a}], "scene": seg.drive, "keyframe": keyframe,
                        "category": category, "when": when, "car": seg.car, "segment": f"{seg.name}"})
    return out


def find_segments(raw: Path) -> list[Path]:
    """Chunk_N/<drive>/<segment>/ folders that have a video and processed logs."""
    out = []
    for chunk in CHUNKS:
        for drive in sorted(p for p in (raw / chunk).iterdir() if p.is_dir()):
            out += sorted((s for s in drive.iterdir() if (s / "video.hevc").exists() and (s / "processed_log").is_dir()),
                          key=lambda s: int(s.name))
    return out


def split_drives(drives: list[str], val_fraction: float, seed: int) -> set[str]:
    """Validation drives: the same fraction of each car's drives, fixed by the seed."""
    val = set()
    for car in ("RAV4", "Civic"):
        mine = sorted(d for d in set(drives) if (d.startswith(RAV4)) == (car == "RAV4"))
        random.Random(f"{seed}-{car}").shuffle(mine)
        val.update(mine[:max(1, round(len(mine) * val_fraction))])
    return val


# ---------------------------------------------------------------------------- frames
def extract_frames(seg_path: Path, frames: list[int], out_dir: Path, size=FRAME_SIZE) -> int:
    """Decode the segment's video once and save the given frames as JPEGs. Resumable: a segment
    whose frames all exist is skipped. Returns the number of frames written."""
    targets = [out_dir / f"{k:04d}.jpg" for k in frames]
    if all(p.exists() for p in targets):
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    select = "+".join(f"eq(n\\,{k})" for k in frames)
    tmp = out_dir / "tmp_%04d.jpg"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-threads", "2", "-r", str(FPS),
                    "-i", str(seg_path / "video.hevc"), "-vf", f"select='{select}',scale={size[0]}:{size[1]}",
                    "-fps_mode", "passthrough", "-q:v", "3", str(tmp)], check=True)
    for i, target in enumerate(targets, start=1):  # ffmpeg numbers the selected frames 1, 2, ...
        (out_dir / f"tmp_{i:04d}.jpg").rename(target)
    return len(targets)


# ---------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--raw", type=Path, default=RAW, help="the folder holding Chunk_1 ... Chunk_10")
    ap.add_argument("--out", type=Path, default=Path("storage/comma2k19"))
    ap.add_argument("--limit", type=int, default=0, help="only the first N segments (spread over the chunks)")
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extract", action="store_true", help="also save the keyframe images (ffmpeg)")
    ap.add_argument("--workers", type=int, default=4, help="parallel ffmpeg processes for --extract")
    args = ap.parse_args()

    segments = find_segments(args.raw)
    if args.limit:
        segments = segments[:: max(1, len(segments) // args.limit)][: args.limit]
    val_drives = split_drives([s.parent.name for s in segments], args.val_fraction, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    counts = {"train": Counter(), "val": Counter()}
    answers = Counter()
    frames_of = {}
    with open(args.out / "train.jsonl", "w") as ftrain, open(args.out / "val.jsonl", "w") as fval:
        for i, path in enumerate(segments):
            seg = Segment(path)
            recs = segment_records(seg)
            split = "val" if seg.drive in val_drives else "train"
            f = fval if split == "val" else ftrain
            for r in recs:
                f.write(json.dumps(r) + "\n")
                counts[split][r["category"] + "/" + r["when"]] += 1
                answers[(r["texts"][0]["user"], r["texts"][0]["assistant"].split(" about ")[0])] += 1
            frames_of[path] = sorted({int(r["keyframe"].rsplit("--", 1)[1]) for r in recs})
            counts[split]["keyframes"] += len(frames_of[path])
            counts[split]["segments"] += 1
            if (i + 1) % 100 == 0:
                print(f"labels: {i + 1}/{len(segments)} segments", flush=True)

    manifest = {
        "source": str(args.raw), "chunks": CHUNKS, "license": "MIT (comma.ai)",
        "image_root": str((args.out / "frames").resolve()), "frame_size": list(FRAME_SIZE),
        "cameras": [CAMERA], "keyframe_every_s": KEYFRAME_EVERY_S, "horizon_s": HORIZON_S,
        "speed_classes_kmh": [[b if b != math.inf else None, n] for b, n in SPEED_CLASSES_KMH],
        "seed": args.seed, "val_fraction": args.val_fraction, "val_drives": sorted(val_drives),
        "counts": {k: dict(v) for k, v in counts.items()},
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest["counts"], indent=1))
    print("answers:")
    for (q, a), n in sorted(answers.items()):
        print(f"  {n:7d}  {q[:45]:45s}  {a}")

    if args.extract:
        root = args.out / "frames"
        done = 0
        with ProcessPoolExecutor(args.workers) as pool:
            jobs = {pool.submit(extract_frames, p, ks, root / CAMERA / p.parent.name / p.name): p
                    for p, ks in frames_of.items() if ks}
            for n, job in enumerate(as_completed(jobs), start=1):
                done += job.result()
                if n % 50 == 0 or n == len(jobs):
                    print(f"frames: {n}/{len(jobs)} segments, {done} images written", flush=True)


if __name__ == "__main__":
    main()
