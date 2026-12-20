#!/usr/bin/env python3
"""Turn DriveLM-nuScenes into flat JSONL records, one per question, with CAN bus values attached.

Each line of the output looks like:

    {"id": "4a0798f8..._behavior_0",
     "images": ["CAM_FRONT/n008-...jpg", "CAM_FRONT_LEFT/...jpg", ...],   # relative to image_root
     "can": {"speed_kmh": 19.81, "accel": 0.905, "yaw_rate": -0.0045, "steer": -0.0366,
             "gap_ms": 9.8, "steer_gap_ms": 4.9,
             "history": {"dt": [-3.0, -2.5, ...], "speed_kmh": [24.1, 23.0, ...], "accel": [...]}},
     "texts": [{"user": "Predict the behavior of the ego vehicle.",
                "assistant": "The ego vehicle is going straight. The ego vehicle is driving fast."}],
     "scene": "scene-0578", "keyframe": "4a0798f8...", "category": "behavior"}

images/texts follow the layout nanoVLM reads; "can" is extra and ignored by image-only models.

CAN values come from the nuScenes CAN bus expansion, taking the record nearest in time to the
keyframe's sample.timestamp:
    speed_kmh  pose.vel[0] * 3.6        forward speed in the car's frame (pose is ~50 Hz)
    accel      pose.accel[0]            longitudinal acceleration, m/s^2
    yaw_rate   pose.rotation_rate[2]    rad/s
    steer      steeranglefeedback.value steering wheel angle, rad (~100 Hz)
    gap_ms / steer_gap_ms               record time minus keyframe time
    history                             speed_kmh and accel at dt seconds before the keyframe
                                        (--history, default every 0.5 s back to 3 s); null where
                                        no pose record lies within --max-gap-ms, e.g. before the
                                        log starts. Only past records: nothing after the keyframe.

Train and val are split by scene (no scene in both) with a fixed seed, from DriveLM's train file:
DriveLM's own val file has no answers. --official-val additionally converts that file to
questions-only records for the DriveLM challenge.

Needs only the Python standard library. Run scripts/prepare_data.py first.
"""
from __future__ import annotations

import argparse
import bisect
import collections
import hashlib
import json
import os
import random
import statistics
import sys
from pathlib import Path

ALL_CAMERAS = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"]
CAMERA_SETS = {"all": ALL_CAMERAS, "front": ["CAM_FRONT"]}
CATEGORIES = ["perception", "prediction", "planning", "behavior"]


class CanBus:
    """Nearest-in-time lookups in nuScenes CAN bus files, one scene at a time."""

    def __init__(self, can_dir: Path):
        self.can_dir = can_dir
        self._scene = None
        self._msgs = {}

    def _load(self, scene: str) -> None:
        if scene != self._scene:
            self._scene, self._msgs = scene, {}
            for msg in ("pose", "steeranglefeedback"):
                p = self.can_dir / f"{scene}_{msg}.json"
                recs = json.loads(p.read_text()) if p.exists() else []
                recs.sort(key=lambda r: r["utime"])
                self._msgs[msg] = (recs, [r["utime"] for r in recs])

    def has(self, scene: str) -> bool:
        return (self.can_dir / f"{scene}_pose.json").exists()

    def nearest(self, scene: str, msg: str, utime: int):
        self._load(scene)
        recs, ts = self._msgs[msg]
        if not recs:
            return None, None
        i = bisect.bisect_left(ts, utime)
        j = min((k for k in (i - 1, i) if 0 <= k < len(ts)), key=lambda k: abs(ts[k] - utime))
        return recs[j], (ts[j] - utime) / 1000.0

    def history(self, scene: str, utime: int, offsets_s: list[float], max_gap_ms: float) -> dict:
        """speed_kmh and accel at utime - offset for each offset (seconds), None where no pose
        record is within max_gap_ms of that time."""
        out = {"dt": [-o for o in offsets_s], "speed_kmh": [], "accel": []}
        for o in offsets_s:
            pose, gap = self.nearest(scene, "pose", utime - round(o * 1e6))
            ok = pose is not None and abs(gap) <= max_gap_ms
            out["speed_kmh"].append(round(pose["vel"][0] * 3.6, 3) if ok else None)
            out["accel"].append(round(pose["accel"][0], 4) if ok else None)
        return out

    def values(self, scene: str, utime: int, max_gap_ms: float):
        pose, gap = self.nearest(scene, "pose", utime)
        if pose is None or abs(gap) > max_gap_ms:
            return None
        steer, sgap = self.nearest(scene, "steeranglefeedback", utime)
        if steer is not None and abs(sgap) > max_gap_ms:
            steer = None
        return {
            "speed_kmh": round(pose["vel"][0] * 3.6, 3),
            "accel": round(pose["accel"][0], 4),
            "yaw_rate": round(pose["rotation_rate"][2], 5),
            "steer": round(steer["value"], 5) if steer else None,
            "gap_ms": round(gap, 1),
            "steer_gap_ms": round(sgap, 1) if steer else None,
        }


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path(os.environ.get("DRIVELM_ROOT", "storage/drivelm")),
                    help="dataset folder made by prepare_data.py (default: $DRIVELM_ROOT or storage/drivelm)")
    ap.add_argument("--qa", default="QA_dataset_nus/v1_1_train_nus.json", help="DriveLM QA file, relative to --root")
    ap.add_argument("--out-dir", type=Path, default=Path("storage/processed"), help="where the JSONL files go")
    ap.add_argument("--cameras", choices=sorted(CAMERA_SETS), default="all",
                    help="all six cameras, or CAM_FRONT only for fast first runs")
    ap.add_argument("--val-frac", type=float, default=0.1, help="share of scenes held out for validation")
    ap.add_argument("--seed", type=int, default=0, help="seed for the scene split")
    ap.add_argument("--no-can", choices=["drop", "keep"], default="drop",
                    help="scenes without CAN data: drop them, or keep them with can=null")
    ap.add_argument("--max-gap-ms", type=float, default=100.0,
                    help="treat CAN as missing when the nearest record is further than this from the keyframe")
    ap.add_argument("--history", default="3.0,0.5",
                    help="CAN history as SPAN,STEP seconds: speed and accel every STEP s back to SPAN s "
                         "before the keyframe; 0,0 = none")
    ap.add_argument("--categories", default=",".join(CATEGORIES), help="comma-separated QA categories to keep")
    ap.add_argument("--limit-keyframes", type=int, default=0, help="only the first N keyframes (for a quick test)")
    ap.add_argument("--official-val", action="store_true",
                    help="also write official_val_questions.jsonl from v1_1_val_nus_q_only.json (no answers)")
    args = ap.parse_args()

    root = args.root.resolve()
    qa_path = root / args.qa
    meta_dir = root / "nuscenes" / "v1.0-trainval"
    image_root = root / "nuscenes" / "samples"
    cameras = CAMERA_SETS[args.cameras]
    cats = [c for c in args.categories.split(",") if c]
    span, step = (float(x) for x in args.history.split(","))
    offsets = [round(span - k * step, 6) for k in range(round(span / step))] if span > 0 else []  # oldest first
    for p in (qa_path, meta_dir / "sample.json", meta_dir / "scene.json", image_root):
        if not p.exists():
            sys.exit(f"missing {p}; run scripts/prepare_data.py first")

    print(f"[load] {qa_path}")
    drivelm = json.loads(qa_path.read_text())
    samples = {s["token"]: s for s in json.loads((meta_dir / "sample.json").read_text())}
    scenes = {s["token"]: s for s in json.loads((meta_dir / "scene.json").read_text())}
    can = CanBus(root / "nuscenes" / "can_bus")

    stats = collections.Counter()
    gaps, steer_gaps = [], []
    records_by_scene = collections.defaultdict(list)
    no_can_scenes, missing_images = set(), 0
    hist_missing = collections.Counter()  # history step (dt) -> keyframes without a record there
    n_kf = 0

    def image_list(kf):
        out = []
        for cam in cameras:
            rel = kf["image_paths"][cam].replace("../nuscenes/samples/", "")
            if not (image_root / rel).exists():
                return None
            out.append(rel)
        return out

    def convert(source, with_answers, tag):
        """Records grouped by scene name. --limit-keyframes counts per source file."""
        nonlocal n_kf, missing_images
        out = collections.defaultdict(list)
        seen = 0
        for sc_tok, sc in source.items():
            for kf_tok, kf in sc["key_frames"].items():
                if args.limit_keyframes and seen >= args.limit_keyframes:
                    return out
                seen += 1
                n_kf += 1
                s = samples.get(kf_tok)
                if s is None:
                    stats[f"{tag}_keyframes_not_in_nuscenes"] += 1
                    continue
                name = scenes[s["scene_token"]]["name"]
                imgs = image_list(kf)
                if imgs is None:
                    missing_images += 1
                    continue
                cv = can.values(name, s["timestamp"], args.max_gap_ms) if can.has(name) else None
                if cv is None:
                    no_can_scenes.add(name)
                    if args.no_can == "drop":
                        stats[f"{tag}_keyframes_dropped_no_can"] += 1
                        continue
                else:
                    if offsets:
                        cv["history"] = can.history(name, s["timestamp"], offsets, args.max_gap_ms)
                        hist_missing.update(dt for dt, v in zip(cv["history"]["dt"], cv["history"]["speed_kmh"]) if v is None)
                        stats[f"{tag}_keyframes_with_history"] += 1
                    gaps.append(abs(cv["gap_ms"]))
                    if cv["steer_gap_ms"] is not None:
                        steer_gaps.append(abs(cv["steer_gap_ms"]))
                stats[f"{tag}_keyframes_used"] += 1
                for cat in cats:
                    for i, qa in enumerate(kf["QA"].get(cat, [])):
                        answer = qa.get("A") or ""
                        if with_answers and not answer:
                            stats[f"{tag}_qa_skipped_empty_answer"] += 1
                            continue
                        out[name].append({
                            "id": f"{kf_tok}_{cat}_{i}",
                            "images": imgs,
                            "can": cv,
                            "texts": [{"user": qa["Q"], "assistant": answer}],
                            "scene": name,
                            "keyframe": kf_tok,
                            "category": cat,
                        })
        return out

    records_by_scene = convert(drivelm, with_answers=True, tag="train_file")

    # scene-level split, reproducible from --seed
    scene_names = sorted(records_by_scene)
    rng = random.Random(args.seed)
    shuffled = scene_names[:]
    rng.shuffle(shuffled)
    n_val = max(1, round(len(shuffled) * args.val_frac)) if args.val_frac > 0 and len(shuffled) > 1 else 0
    val_scenes = set(shuffled[:n_val])
    splits = {"train": [s for s in scene_names if s not in val_scenes], "val": sorted(val_scenes)}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split, names in splits.items():
        path = args.out_dir / f"{split}.jsonl"
        c = collections.Counter()
        with open(path, "w") as f:
            for name in names:
                for rec in records_by_scene[name]:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    c[rec["category"]] += 1
        counts[split] = {"scenes": len(names), "records": sum(c.values()), "by_category": dict(c)}

    if args.official_val:
        val_path = root / "QA_dataset_nus" / "v1_1_val_nus_q_only.json"
        n_kf_before = n_kf
        official = convert(json.loads(val_path.read_text()), with_answers=False, tag="official_val")
        with open(args.out_dir / "official_val_questions.jsonl", "w") as f:
            n = 0
            for name in sorted(official):
                for rec in official[name]:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n += 1
        counts["official_val_questions"] = {"scenes": len(official), "records": n, "keyframes": n_kf - n_kf_before}

    manifest = {
        "source_qa": str(args.qa), "source_qa_sha256": sha256(qa_path),
        "image_root": str(image_root), "cameras": cameras, "categories": cats,
        "seed": args.seed, "val_frac": args.val_frac, "no_can": args.no_can, "max_gap_ms": args.max_gap_ms,
        "history_dt": [-o for o in offsets], "history_missing": {str(k): v for k, v in sorted(hist_missing.items())},
        "limit_keyframes": args.limit_keyframes,
        "counts": counts, "stats": dict(stats),
        "scenes_without_can": sorted(no_can_scenes), "keyframes_missing_images": missing_images,
        "val_scenes": splits["val"],
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # summary
    print(f"\n[done] wrote {args.out_dir}/train.jsonl, val.jsonl, manifest.json"
          + (", official_val_questions.jsonl" if args.official_val else ""))
    print(f"  image_root: {image_root}  (paths in the records are relative to it)")
    print(f"  cameras ({len(cameras)} images per record): {', '.join(cameras)}")
    for split, c in counts.items():
        cat_txt = ", ".join(f"{k} {v}" for k, v in c.get("by_category", {}).items())
        print(f"  {split:24s} scenes {c['scenes']:4d}  records {c['records']:7d}  {cat_txt}")
    for k, v in sorted(stats.items()):
        print(f"  {k}: {v}")
    print(f"  scenes without CAN ({args.no_can}): {len(no_can_scenes)}"
          + (f"  {', '.join(sorted(no_can_scenes)[:5])}{' …' if len(no_can_scenes) > 5 else ''}" if no_can_scenes else ""))
    print(f"  keyframes with missing images (skipped): {missing_images}")
    if offsets:
        print("  history steps without a pose record: "
              + ", ".join(f"{-o:+.1f}s {hist_missing[-o]}" for o in offsets))
    if gaps:
        print(f"  |keyframe - pose| gap: median {statistics.median(gaps):.1f} ms, max {max(gaps):.1f} ms")
    if steer_gaps:
        print(f"  |keyframe - steer| gap: median {statistics.median(steer_gaps):.1f} ms, max {max(steer_gaps):.1f} ms")


if __name__ == "__main__":
    main()
