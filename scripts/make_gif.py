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

Writes a light and a dark version (drive.gif and drive_dark.gif) in the style of scripts/figure_style.py.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402
from figure_style import THEMES, Theme, card, chip, panel_title, plain_axes, rounded_image, use, verdict  # noqa: E402
from PIL import Image  # noqa: E402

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

    for t in THEMES:
        use(t)
        score = write_gif(t, args, recs, preds, curve, kf_t, kf_v)
    print(f"{args.scene}: {len(recs)} keyframes over {kf_t[-1]:.1f} s; cameras only {score['image_only']}/{len(recs)}, "
          f"cameras + CAN {score['image_can']}/{len(recs)} right; wrote {args.out} and its _dark version "
          f"({args.out.stat().st_size / 1e6:.1f} MB)")


def frame(t: Theme, args, recs, i, preds, curve, kf_t, kf_v, score) -> Image.Image:
    """One keyframe: the front cameras, the speed curve so far, and both models' answers."""
    r = recs[i]
    ref = r["texts"][0]["assistant"]
    by_cam = {p.split("/")[0]: p for p in r["images"]}
    fig = plt.figure(figsize=(10, 5.9), dpi=120)
    W, H = fig.get_size_inches()
    gap = 0.008
    w = (1 - 2 * gap) / 3
    h = w * W / H * 9 / 16
    top = 0.905
    for j, cam in enumerate(FRONT):
        ax = fig.add_axes([j * (w + gap), top - h, w, h])
        rounded_image(ax, Image.open(args.image_root / by_cam[cam]).convert("RGB").resize((640, 360), Image.LANCZOS),
                      radius=0.04)
        chip(ax, t, 0.035, 0.92, cam.replace("CAM_", "").replace("_", " ").lower(), size=7.5)
    fig.text(0.004, 0.975, f"Driving through held-out {args.scene}", fontsize=13, fontweight="semibold",
             color=t.ink, va="top")
    fig.text(0.996, 0.972, f"keyframe {i + 1} of {len(recs)}  ·  t = {kf_t[i]:.1f} s", fontsize=9.5,
             color=t.ink2, va="top", ha="right")

    ax = fig.add_axes([0.055, 0.09, 0.36, 0.34])
    ax.plot([x for x, _ in curve], [v for _, v in curve], color=t.axis, lw=2)
    ax.plot([x for x, _ in curve if x <= kf_t[i]], [v for x, v in curve if x <= kf_t[i]], color=t.blue, lw=2.4)
    ax.scatter(kf_t, kf_v, s=26, color=t.surface, edgecolors=t.ink2, zorder=3, linewidths=1.2)
    ax.scatter([kf_t[i]], [kf_v[i]], s=110, color=t.blue, edgecolors=t.surface, zorder=4, linewidths=2)
    ax.annotate(f"{kf_v[i]:.1f} km/h", (kf_t[i], kf_v[i]), xytext=(0, 11), textcoords="offset points",
                ha="center", fontsize=9.5, fontweight="semibold", color=t.ink)
    vmax = max(v for _, v in curve)
    ax.set_ylim(min(0, min(v for _, v in curve)) - 1, vmax * 1.35 + 2)
    ax.set_xlim(curve[0][0], curve[-1][0])
    ax.set_xlabel("time in scene (s)", fontsize=8.5)
    ax.grid(axis="x", visible=False)
    panel_title(ax, t, "Speed from the CAN bus", "km/h · dots are keyframes")

    ax = plain_axes(fig, [0.465, 0.03, 0.535, 0.44])
    rows = [("REFERENCE", ref, None), ("CAMERAS ONLY", preds[("image_only", r["keyframe"])], "image_only"),
            ("CAMERAS + CAN", preds[("image_can", r["keyframe"])], "image_can")]
    ch, g = 0.3, 0.05
    y = 1.0 + g
    for label, text, e in rows:
        y -= ch + g
        card(ax, t, 0, y, 1, ch, radius=0.03)
        ax.text(0.03, y + ch - 0.07, label, fontsize=7.5, color=t.blue if e == "image_can" else t.ink2,
                fontweight="semibold", va="center")
        ax.text(0.03, y + ch * 0.36, text.replace(". The", ".\nThe"), fontsize=8.8,
                color=t.ink2 if e is None else t.ink, va="center", linespacing=1.35)
        if e:
            ok = text == ref
            score[e] += ok
            verdict(ax, t, 0.97, y + ch - 0.07, ok, size=7.5)
            ax.text(0.78, y + ch - 0.07, f"{score[e]}/{i + 1} so far", fontsize=7.5, color=t.ink2, va="center",
                    ha="right")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=t.surface)
    plt.close(fig)
    return Image.open(buf).convert("RGB")


def write_gif(t: Theme, args, recs, preds, curve, kf_t, kf_v) -> dict:
    score = {"image_only": 0, "image_can": 0}
    frames = [frame(t, args, recs, i, preds, curve, kf_t, kf_v, score) for i in range(len(recs))]
    durations = [args.hold_ms] * len(frames)
    durations[-1] = args.hold_ms * 2  # pause on the last keyframe before looping

    # one shared palette keeps the file small and the colours steady between frames
    strip = Image.new("RGB", (frames[0].width, frames[0].height * len(frames)))
    for k, f in enumerate(frames):
        strip.paste(f, (0, k * f.height))
    # photos get 236 colours; the interface colours get exact slots so text and marks stay true
    photo = strip.quantize(colors=236, method=Image.Quantize.MEDIANCUT).getpalette()[: 236 * 3]
    ui = ["#ffffff", "#000000", t.surface, t.card, t.border, t.ink, t.ink2, t.axis, t.grid, t.blue, t.good, t.bad,
          t.scrim]
    ui_rgb = [int(c[k: k + 2], 16) for c in ui for k in (1, 3, 5)]
    palette = Image.new("P", (1, 1))
    palette.putpalette(ui_rgb + photo + [0] * (768 - len(ui_rgb) - len(photo)))
    gif = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    out = args.out.with_name(f"{args.out.stem}{t.suffix}.gif")
    out.parent.mkdir(parents=True, exist_ok=True)
    gif[0].save(out, save_all=True, append_images=gif[1:], duration=durations, loop=0, optimize=True)
    return score


if __name__ == "__main__":
    main()
