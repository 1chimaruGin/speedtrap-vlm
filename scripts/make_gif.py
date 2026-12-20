#!/usr/bin/env python3
"""Animated GIF for the README: drive through one held-out scene, keyframe by keyframe, with the
front cameras, the CAN speed curve, and the camera-only vs camera+CAN answers to the behavior question.

    python scripts/make_gif.py --pick best         # the README GIF: a scene where CAN helps most
    python scripts/make_gif.py --pick rule         # a scene chosen without looking at answers
    python scripts/make_gif.py --scene scene-0539

CPU only: it reuses the answers eval.py wrote (<run>/eval_behavior.jsonl for image_only and
image_can), so run eval.py on both runs first.
    --pick best  hand-picked by result: the held-out scene where camera+CAN gets the most more keyframes
                 right than camera-only, among scenes whose speed changes by at least --min-speed-range
                 km/h (so the speed curve shows something); ties: more right with CAN, wider speed range
    --pick rule  chosen without looking at any answer: the most keyframes, ties broken by the widest
                 speed range, then by name DriveLM only has images at its keyframes (about 2.5 s apart), so this is a
slideshow at real keyframe times, not a video; the speed curve between keyframes is the real CAN data.
"""
from __future__ import annotations

import argparse
import io
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

INK, MUTED, GRID = "#1f2328", "#59636e", "#d0d7de"
BLUE, ORANGE, GREEN, RED = "#0072B2", "#E69F00", "#1a7f37", "#cf222e"
FRONT = ["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT"]


def keyframe_time(rec: dict) -> int:
    front = next(p for p in rec["images"] if p.startswith("CAM_FRONT/"))
    return int(re.search(r"__(\d+)\.jpg$", front).group(1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs-dir", type=Path, default=Path("storage/runs"))
    ap.add_argument("--suffix", default="_5ep")
    ap.add_argument("--data", type=Path, default=Path("storage/processed"))
    ap.add_argument("--image-root", type=Path, default=Path("storage/drivelm/nuscenes/samples"))
    ap.add_argument("--can-dir", type=Path, default=Path("storage/drivelm/nuscenes/can_bus"))
    ap.add_argument("--scene", default=None, help="overrides --pick")
    ap.add_argument("--pick", choices=["best", "rule"], default="best")
    ap.add_argument("--min-speed-range", type=float, default=10.0, help="km/h, for --pick best")
    ap.add_argument("--hold-ms", type=int, default=2400, help="time each keyframe stays on screen")
    ap.add_argument("--out", type=Path, default=Path("assets/drive.gif"))
    args = ap.parse_args()

    by_scene = defaultdict(list)
    for r in map(json.loads, open(args.data / "val.jsonl")):
        if r["category"] == "behavior" and r.get("can"):
            by_scene[r["scene"]].append(r)
    preds = {}
    for e in ("image_only", "image_can"):
        for row in map(json.loads, open(args.runs_dir / f"{e}{args.suffix}" / "eval_behavior.jsonl")):
            preds[(e, row["keyframe"])] = row["prediction"]
    right = lambda e, s: sum(preds[(e, r["keyframe"])] == r["texts"][0]["assistant"] for r in by_scene[s])
    speed_range = lambda s: max(r["can"]["speed_kmh"] for r in by_scene[s]) - min(r["can"]["speed_kmh"] for r in by_scene[s])
    if args.scene is None and args.pick == "rule":
        args.scene = max(by_scene, key=lambda s: (len(by_scene[s]), speed_range(s), s))
    elif args.scene is None:
        moving = [s for s in by_scene if speed_range(s) >= args.min_speed_range]
        args.scene = max(moving, key=lambda s: (right("image_can", s) - right("image_only", s),
                                                right("image_can", s), speed_range(s), s))
    recs = sorted(by_scene[args.scene], key=keyframe_time)

    t0 = keyframe_time(recs[0])
    t_end = keyframe_time(recs[-1])
    pose = json.loads((args.can_dir / f"{args.scene}_pose.json").read_text())
    curve = [((p["utime"] - t0) / 1e6, p["vel"][0] * 3.6) for p in pose
             if t0 - 1.5e6 <= p["utime"] <= t_end + 1.5e6]
    kf_t = [(keyframe_time(r) - t0) / 1e6 for r in recs]
    kf_v = [r["can"]["speed_kmh"] for r in recs]
    vmax = max(v for _, v in curve)

    frames, durations = [], []
    score = {"image_only": 0, "image_can": 0}
    for i, r in enumerate(recs):
        ref = r["texts"][0]["assistant"]
        by_cam = {p.split("/")[0]: p for p in r["images"]}
        fig = plt.figure(figsize=(10, 5.9), dpi=100)
        fig.patch.set_facecolor("white")
        for j, cam in enumerate(FRONT):
            ax = fig.add_axes([0.005 + j * 0.332, 0.545, 0.328, 0.37])
            im = Image.open(args.image_root / by_cam[cam]).convert("RGB")
            ax.imshow(im.resize((520, 292)), aspect="auto")
            ax.set_axis_off()
            ax.text(0.02, 0.95, cam.replace("CAM_", "").replace("_", " ").lower(), transform=ax.transAxes,
                    fontsize=8, color="white", va="top", bbox=dict(boxstyle="round,pad=0.25", fc="black", alpha=0.55, lw=0))
        fig.text(0.008, 0.975, f"Driving through held-out {args.scene}", fontsize=12.5, fontweight="bold",
                 color=INK, va="top")
        fig.text(0.992, 0.975, f"keyframe {i + 1}/{len(recs)}   ·   t = {kf_t[i]:.1f} s", fontsize=10,
                 color=MUTED, va="top", ha="right")

        # speed curve with a cursor at this keyframe
        ax = fig.add_axes([0.065, 0.085, 0.36, 0.38])
        ax.plot([t for t, _ in curve], [v for _, v in curve], color=GRID, lw=2)
        ax.plot([t for t, _ in curve if t <= kf_t[i]], [v for t, v in curve if t <= kf_t[i]], color=BLUE, lw=2.2)
        ax.scatter(kf_t, kf_v, s=22, color="white", edgecolors=MUTED, zorder=3, linewidths=1.2)
        ax.scatter([kf_t[i]], [kf_v[i]], s=90, color=BLUE, edgecolors="white", zorder=4, linewidths=1.5)
        ax.annotate(f"{kf_v[i]:.1f} km/h", (kf_t[i], kf_v[i]), xytext=(0, 10), textcoords="offset points",
                    ha="center", fontsize=9.5, fontweight="bold", color=BLUE,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
        ax.set_ylim(min(0, min(v for _, v in curve)) - 1, vmax * 1.3 + 2)
        ax.set_xlim(curve[0][0], curve[-1][0])
        ax.set_xlabel("time in scene (s)", fontsize=8.5, color=MUTED)
        ax.set_title("speed from the CAN bus (km/h)", fontsize=9.5, loc="left", color=INK)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color(GRID)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.grid(color=GRID, lw=0.5)

        # answers
        ax = fig.add_axes([0.47, 0.03, 0.525, 0.47])
        ax.set_axis_off()
        ax.text(0, 0.97, "Q: Predict the behavior of the ego vehicle.", fontsize=10, fontweight="bold", color=INK, va="top")
        ax.text(0, 0.84, "reference", fontsize=8.5, color=MUTED, va="top")
        ax.text(0, 0.765, ref.replace(". The", ".\nThe"), fontsize=9.3, color=INK, va="top", linespacing=1.35)
        y = 0.52
        for e, label, color in (("image_only", "cameras only", ORANGE), ("image_can", "cameras + CAN", BLUE)):
            ans = preds[(e, r["keyframe"])]
            ok = ans == ref
            score[e] += ok
            ax.text(0, y, label, fontsize=8.5, color=color, fontweight="bold", va="top")
            ax.text(0.30, y, f"{score[e]}/{i + 1} right so far", fontsize=8, color=MUTED, va="top")
            ax.text(0.97, y - 0.06, "✓" if ok else "✗", fontsize=17, color=GREEN if ok else RED, ha="right",
                    va="top", fontweight="bold")
            ax.text(0, y - 0.075, ans.replace(". The", ".\nThe"), fontsize=9.3, color=INK, va="top", linespacing=1.35)
            y -= 0.26
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor="white")
        plt.close(fig)
        frames.append(Image.open(buf).convert("RGB"))
        durations.append(args.hold_ms)
    durations[-1] = args.hold_ms * 2  # pause on the last keyframe before looping

    # one shared palette keeps the file small and the colours steady between frames
    strip = Image.new("RGB", (frames[0].width, frames[0].height * len(frames)))
    for k, f in enumerate(frames):
        strip.paste(f, (0, k * f.height))
    # photos get 240 colours; the interface colours get exact slots so text and marks stay true
    photo = strip.quantize(colors=240, method=Image.Quantize.MEDIANCUT).getpalette()[: 240 * 3]
    ui = ["#ffffff", "#000000", INK, MUTED, GRID, BLUE, ORANGE, GREEN, RED]
    ui_rgb = [int(c[k: k + 2], 16) for c in ui for k in (1, 3, 5)]
    palette = Image.new("P", (1, 1))
    palette.putpalette(ui_rgb + photo + [0] * (768 - len(ui_rgb) - len(photo)))
    gif = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    gif[0].save(args.out, save_all=True, append_images=gif[1:], duration=durations, loop=0, optimize=True)
    print(f"{args.scene}: {len(recs)} keyframes over {kf_t[-1]:.1f} s; cameras only {score['image_only']}/{len(recs)}, "
          f"cameras + CAN {score['image_can']}/{len(recs)} right; wrote {args.out} "
          f"({args.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
