"""CAN bus helpers: normalization stats, the text form, and the fixed-seed swap for can_swapped."""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

CAN_FIELDS = ("speed_kmh", "accel", "yaw_rate", "steer")


def compute_can_stats(train_jsonl: str | Path) -> dict:
    """Mean and std of each CAN field over the unique keyframes of the training split."""
    seen, values = set(), {f: [] for f in CAN_FIELDS}
    with open(train_jsonl) as f:
        for line in f:
            r = json.loads(line)
            if r["keyframe"] in seen or not r.get("can"):
                continue
            seen.add(r["keyframe"])
            for k in CAN_FIELDS:
                if r["can"].get(k) is not None:
                    values[k].append(float(r["can"][k]))
    stats = {"fields": list(CAN_FIELDS), "keyframes": len(seen), "mean": {}, "std": {}}
    for k, v in values.items():
        m = sum(v) / len(v)
        stats["mean"][k] = m
        stats["std"][k] = max(math.sqrt(sum((x - m) ** 2 for x in v) / max(1, len(v) - 1)), 1e-6)
    return stats


def can_sentence(can: dict | None) -> str:
    if not can:
        return "Vehicle state: unavailable."
    parts = [f"speed {can['speed_kmh']:.1f} km/h", f"longitudinal acceleration {can['accel']:.2f} m/s²",
             f"yaw rate {can['yaw_rate']:.3f} rad/s"]
    if can.get("steer") is not None:
        parts.append(f"steering angle {can['steer']:.3f} rad")
    return "Vehicle state: " + ", ".join(parts) + "."


def swap_map(keyframes: list[str], scene_of: dict[str, str], seed: int) -> dict[str, str]:
    """keyframe -> donor keyframe from a different scene; fixed by seed, never itself."""
    order = sorted(keyframes)
    random.Random(seed).shuffle(order)
    n = len(order)
    out = {}
    for i, kf in enumerate(order):
        for step in range(n // 2, n // 2 + n):  # start half-way round, move on until the scene differs
            donor = order[(i + step) % n]
            if donor != kf and scene_of[donor] != scene_of[kf]:
                break
        out[kf] = donor
    return out
