#!/usr/bin/env python3
"""Draw the README figures from finished runs (CPU only, no model needed).

    python scripts/make_figures.py

Reads storage/runs/<experiment>_5ep/{log.jsonl, eval_behavior.json} and assets/demo.json
(scripts/make_demo.py), and writes into assets/:
    behavior_accuracy.png   steering / speed accuracy on all held-out behavior questions
    val_loss.png            validation loss over training, overall and on behavior questions
    scale_up.png            image_can at 384x224 / 512x288 / 512x288 for 10 epochs (needs those runs' evals)
    demo_<n>.png            six cameras + CAN + every experiment's answer for one keyframe
    scene_demo.png          perception / prediction / planning answers on one keyframe (scene_demo.json)
    teaser.png              README header: front cameras, CAN, camera-only vs camera+CAN answer, headline numbers
"""
from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

# Fixed color per experiment (Okabe-Ito, designed to stay distinct with color blindness).
EXP = {
    "image_can": ("cameras + CAN encoder", "#0072B2"),
    "can_text": ("cameras + CAN as text", "#56B4E9"),
    "can_swapped": ("cameras + wrong CAN", "#D55E00"),
    "image_only": ("cameras only", "#E69F00"),
    "can_only": ("CAN only", "#009E73"),
}
INK, MUTED, GRID = "#1f2328", "#59636e", "#d0d7de"
CAM_GRID = [["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT"], ["CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"]]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def majority_baseline(eval_jsonl: Path) -> dict:
    """Accuracy of always answering the most common class (steering, speed, whole answer)."""
    import collections
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from utils import BehaviorScorer

    refs = [r["reference"] for r in map(json.loads, open(eval_jsonl))]
    parts = [BehaviorScorer.parse(r) for r in refs]
    top = lambda xs: collections.Counter(xs).most_common(1)[0][1] / len(xs)
    return {"exact_match": top(refs), "steering_accuracy": top([p[0] for p in parts]),
            "speed_accuracy": top([p[1] for p in parts])}


def behavior_accuracy(runs: Path, suffix: str, out: Path):
    scores = {e: json.loads((runs / f"{e}{suffix}" / "eval_behavior.json").read_text()) for e in EXP}
    order = sorted(EXP, key=lambda e: scores[e]["exact_match"])
    n = scores[order[0]]["questions"]
    base = majority_baseline(runs / f"image_can{suffix}" / "eval_behavior.jsonl")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), sharey=True)
    for ax, (key, title) in zip(axes, [("speed_accuracy", "Speed class (5 classes)"),
                                       ("steering_accuracy", "Steering class (5 classes)"),
                                       ("exact_match", "Whole answer exactly right")]):
        vals = [scores[e][key] * 100 for e in order]
        ax.barh(range(len(order)), vals, height=0.62, color=[EXP[e][1] for e in order], edgecolor="white", linewidth=2)
        for i, v in enumerate(vals):
            ax.text(v + 1.5, i, f"{v:.0f}%", va="center", fontsize=9, color=INK)
        b = base[key] * 100
        ax.axvline(b, color=MUTED, lw=1.2, ls=(0, (3, 2)), zorder=3)
        ax.text(b + 1.5, -0.62, f"majority guess {b:.0f}%", fontsize=7.5, color=MUTED, va="center")
        ax.set_ylim(-0.95, len(order) - 0.55)
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(0, 112)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.grid(axis="y", visible=False)
        ax.set_title(title, fontsize=10.5, loc="left", color=INK)
    axes[0].set_yticks(range(len(order)), [EXP[e][0] for e in order])
    axes[0].tick_params(axis="y", length=0, labelcolor=INK)
    fig.suptitle(f"Behavior question accuracy on {n} held-out keyframes (greedy decoding)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def val_loss(runs: Path, suffix: str, out: Path):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ends = {}
    for e, (label, color) in EXP.items():
        recs = [r for r in map(json.loads, open(runs / f"{e}{suffix}" / "log.jsonl")) if r["kind"] == "val"]
        spe = json.loads((runs / f"{e}{suffix}" / "config.json").read_text())["steps_per_epoch"]
        last = {}
        for r in recs:  # a resumed run may log a step twice; keep the last
            last[r["step"]] = r
        steps = sorted(s for s in last if s > 0)
        ax.plot([s / spe for s in steps], [last[s]["val_loss"] for s in steps], color=color, lw=2, label=label)
        ends[e] = last[steps[-1]]["val_loss"]
    ax.set_xlabel("epoch")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_ylabel("validation loss (answer tokens)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title("Validation loss on held-out scenes, all question types\n"
                 "(fixed 400-question subset, measured every half epoch)", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


# The scale-up steps of image_can: run folder, label, color (one blue hue, light -> dark = later step).
SCALE_UP = [("image_can_5ep", "384×224, 5 epochs", "#9ecae1"),
            ("image_can_512_5ep", "512×288, 5 epochs", "#4292c6"),
            ("image_can_512_10ep", "512×288, 10 epochs", "#08519c")]


def scale_up(runs: Path, out: Path):
    """image_can at a higher image resolution, then trained twice as long: DriveLM match F1,
    behavior exact match and validation loss, one panel each."""
    runs_ok = [r for r in SCALE_UP if (runs / r[0] / "eval_drivelm.json").exists()]
    if len(runs_ok) < 2:
        return
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), gridspec_kw={"width_ratios": [1, 1, 1.35]})
    panels = [("match_f1", "eval_drivelm.json", 1, "Object positions: match F1\n(121 questions, within 16 px)"),
              ("exact_match", "eval_behavior.json", 100, "Behavior: exact match, %\n(388 questions)")]
    for ax, (key, fname, scale, title) in zip(axes, panels):
        vals = [json.loads((runs / r / fname).read_text())[key] * scale for r, _, _ in runs_ok]
        ax.bar(range(len(vals)), vals, width=0.62, color=[c for *_, c in runs_ok], edgecolor="white", linewidth=2)
        for i, v in enumerate(vals):
            ax.text(i, v + max(vals) * 0.02, f"{v:.1f}", ha="center", va="bottom", fontsize=10, color=INK)
        ax.set_xticks(range(len(vals)), [label.replace(", ", "\n") for _, label, _ in runs_ok], fontsize=8.5)
        ax.tick_params(axis="x", length=0, labelcolor=INK)
        ax.set_ylim(0, max(vals) * 1.18)
        ax.grid(axis="x", visible=False)
        ax.set_title(title, loc="left", fontsize=10.5)
    ax = axes[2]
    for r, label, color in runs_ok:
        last = {}
        for rec in map(json.loads, open(runs / r / "log.jsonl")):
            if rec["kind"] == "val":
                last[rec["step"]] = rec["val_loss"]
        spe = json.loads((runs / r / "config.json").read_text())["steps_per_epoch"]
        steps = sorted(s for s in last if s > 0)
        xs, ys = [s / spe for s in steps], [last[s] for s in steps]
        ax.plot(xs, ys, color=color, lw=2, label=label)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.set_xlim(0, 10.3)
    ax.set_xticks([0, 2, 4, 6, 8, 10])
    ax.set_xlabel("epoch")
    ax.set_title("Validation loss (400 held-out questions)", loc="left", fontsize=10.5)
    fig.suptitle("image_can scale-up: sharper images, then twice the training", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def demo(demo_json: Path, image_root: Path, out_dir: Path):
    items = json.loads(demo_json.read_text())
    for n, d in enumerate(items, 1):
        by_cam = {p.split("/")[0]: p for p in d["images"]}
        fig = plt.figure(figsize=(12, 7.6))
        gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.25], hspace=0.08, wspace=0.03)
        for i, row in enumerate(CAM_GRID):
            for j, cam in enumerate(row):
                ax = fig.add_subplot(gs[i, j])
                im = Image.open(image_root / by_cam[cam]).convert("RGB")
                im.thumbnail((640, 360))
                ax.imshow(im)
                ax.set_axis_off()
                ax.text(8, 22, cam.replace("CAM_", "").replace("_", " ").lower(), fontsize=8.5, color="white",
                        bbox=dict(boxstyle="round,pad=0.25", fc="black", alpha=0.55, lw=0))
        ax = fig.add_subplot(gs[2, :])
        ax.set_axis_off()
        c = d["can"]
        lines = [(f"CAN bus at this keyframe:  speed {c['speed_kmh']:.1f} km/h,  acceleration {c['accel']:.2f} m/s²,  "
                  f"yaw rate {c['yaw_rate']:.3f} rad/s,  steering {c['steer']:.2f} rad", MUTED, "normal"),
                 (f"Q: {d['behavior']['question']}", INK, "bold"),
                 (f"reference:  {d['behavior']['reference']}", INK, "normal")]
        ref = d["behavior"]["reference"]
        for e, (label, color) in EXP.items():
            a = d["behavior"]["answers"][e]
            mark = "✓" if a == ref else "✗"
            lines.append((f"{mark} {label + ':':<24} {a}", color if a != ref else INK, "normal"))
        y = 0.97
        for text, color, weight in lines:
            ax.text(0.0, y, text, transform=ax.transAxes, fontsize=9.6, color=color, fontweight=weight,
                    family="DejaVu Sans Mono" if text[:1] in "✓✗" else "DejaVu Sans", va="top")
            y -= 0.112
        fig.suptitle(f"Held-out {d['scene']} (never seen in training)", x=0.125, ha="left", y=0.93,
                     fontsize=12, fontweight="bold")
        fig.savefig(out_dir / f"demo_{n}.png", dpi=110)
        plt.close(fig)


def teaser(demo_json: Path, image_root: Path, runs: Path, suffix: str, out: Path, which: int = 1):
    """README header: the three front cameras of one demo keyframe with its CAN reading, the
    camera-only vs camera+CAN answers, and the headline accuracy numbers."""
    from matplotlib.patches import FancyBboxPatch

    d = json.loads(demo_json.read_text())[which]
    by_cam = {p.split("/")[0]: p for p in d["images"]}
    exact = {e: json.loads((runs / f"{e}{suffix}" / "eval_behavior.json").read_text())["exact_match"] * 100
             for e in ("image_only", "can_swapped", "image_can")}
    fig = plt.figure(figsize=(13, 6.2))
    for j, cam in enumerate(["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT"]):
        ax = fig.add_axes([0.005 + j * 0.332, 0.50, 0.326, 0.49])
        im = Image.open(image_root / by_cam[cam]).convert("RGB")
        im.thumbnail((800, 450))
        ax.imshow(im, aspect="auto")
        ax.set_axis_off()
        ax.text(0.015, 0.95, cam.replace("CAM_", "").replace("_", " ").lower(), transform=ax.transAxes,
                fontsize=9, color="white", va="top", bbox=dict(boxstyle="round,pad=0.3", fc="black", alpha=0.55, lw=0))
        if cam == "CAM_FRONT":
            c = d["can"]
            ax.text(0.5, 0.06, f"CAN  {c['speed_kmh']:.1f} km/h · {c['accel']:+.2f} m/s² · steer {c['steer']:+.2f} rad",
                    transform=ax.transAxes, ha="center", fontsize=9, color="white", family="DejaVu Sans Mono",
                    bbox=dict(boxstyle="round,pad=0.4", fc="#0072B2", alpha=0.92, lw=0))

    # left: question and two answers as chat bubbles
    ax = fig.add_axes([0.005, 0.03, 0.63, 0.42])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ref = d["behavior"]["reference"]
    rows = [("question", "Predict the behavior of the ego vehicle.", "#f6f8fa", MUTED),
            ("cameras only", d["behavior"]["answers"]["image_only"], "#fff4e5", "#b35c00"),
            ("cameras + CAN", d["behavior"]["answers"]["image_can"], "#e8f2fb", "#0072B2")]
    y = 0.98
    for who, text, fc, tag in rows:
        ax.add_patch(FancyBboxPatch((0.0, y - 0.27), 0.93, 0.25, boxstyle="round,pad=0.0,rounding_size=0.03",
                                    fc=fc, ec="none"))
        ax.text(0.015, y - 0.065, who, fontsize=9, color=tag, fontweight="bold", va="center")
        ax.text(0.015, y - 0.18, text, fontsize=10.5, color=INK, va="center")
        if who != "question":
            ok = text == ref
            ax.text(0.965, y - 0.145, "✓" if ok else "✗", fontsize=18, va="center", ha="center",
                    color="#1a7f37" if ok else "#cf222e", fontweight="bold")
        y -= 0.31
    ax.text(0.0, 0.0, f"reference: {ref}   (held-out {d['scene']})", fontsize=8.5, color=MUTED, va="bottom")

    # right: headline numbers
    ax = fig.add_axes([0.775, 0.07, 0.21, 0.30])
    labels = [("image_only", "cameras only", "#E69F00"), ("can_swapped", "+ wrong CAN", "#D55E00"),
              ("image_can", "+ CAN", "#0072B2")]
    vals = [exact[e] for e, _, _ in labels]
    ax.barh(range(3), vals, color=[c for *_, c in labels], height=0.6, edgecolor="white", linewidth=2)
    for i, v in enumerate(vals):
        ax.text(v + 2, i, f"{v:.0f}%", va="center", fontsize=11, fontweight="bold" if i == 2 else "normal")
    ax.set_yticks(range(3), [label for _, label, _ in labels])
    ax.tick_params(axis="y", length=0, labelcolor=INK, labelsize=10)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100], ["0", "50", "100%"])
    ax.grid(axis="y", visible=False)
    ax.set_title("Behavior answers exactly right\n(388 held-out keyframes)", loc="left", fontsize=10, color=INK)
    fig.savefig(out, dpi=110)
    plt.close(fig)

OBJ_TAG = r"<(c\d+),(CAM_[A-Z_]+),([\d.]+),([\d.]+)>"


def scene_demo(demo_json: Path, image_root: Path, out: Path):
    """Six cameras with the reference objects (white) and the objects the model named (blue), then
    each question with the reference and the model's answer."""
    import re

    d = json.loads(demo_json.read_text())
    by_cam = {p.split("/")[0]: p for p in d["images"]}
    model_objs = []
    for q in d["qa"]:
        if q["question"].startswith("What are the important objects"):
            model_objs = [(m[0], m[1], float(m[2]), float(m[3])) for m in re.findall(OBJ_TAG, q["answer"])]
    short = lambda t: re.sub(OBJ_TAG, lambda m: m.group(1), t)
    norm = lambda t: " ".join(t.lower().split())

    # text block first, to know its height
    blocks = []
    for q in d["qa"]:
        ok = norm(q["answer"]) == norm(q["reference"])
        blocks.append([(f"[{q['category']}]  {short(q['question'])}", INK, "bold")]
                      + [(ln, MUTED, "normal") for ln in textwrap.wrap("reference:  " + short(q["reference"]), 170)]
                      + [(ln, "#0072B2", "normal") for ln in textwrap.wrap(("✓ " if ok else "") + "model:  "
                                                                           + short(q["answer"]), 170)])
    n_lines = sum(len(b) for b in blocks) + len(blocks)
    img_h, line_h = 5.6, 0.205
    fig = plt.figure(figsize=(13, img_h + 0.5 + n_lines * line_h))
    H = img_h + 0.5 + n_lines * line_h
    top = 1 - 0.45 / H
    cell_h = (img_h / H) / 2
    for i, row in enumerate(CAM_GRID):
        for j, cam in enumerate(row):
            ax = fig.add_axes([0.003 + j * 0.333, top - (i + 1) * cell_h + 0.004, 0.329, cell_h - 0.008])
            im = Image.open(image_root / by_cam[cam]).convert("RGB")
            w, h = im.size
            ax.imshow(im.resize((800, 450)), extent=[0, w, h, 0])
            ax.set_xlim(0, w)
            ax.set_ylim(h, 0)
            ax.set_axis_off()
            ax.text(18, 40, cam.replace("CAM_", "").replace("_", " ").lower(), fontsize=8.5, color="white",
                    va="top", bbox=dict(boxstyle="round,pad=0.25", fc="black", alpha=0.55, lw=0))
            for o in d["objects"]:
                if o["camera"] == cam:
                    ax.scatter([o["x"]], [o["y"]], s=420, facecolors="none", edgecolors="white", linewidths=2.6)
                    left = o["x"] > w - 160  # keep labels near the right edge inside the image
                    ax.text(o["x"] + (-48 if left else 48), o["y"] - 48, o["id"], fontsize=8.5, color=INK,
                            fontweight="bold", ha="right" if left else "left",
                            bbox=dict(boxstyle="round,pad=0.2", fc="white", lw=0))
            for mid, mcam, x, y in model_objs:
                if mcam == cam:
                    ax.scatter([x], [y], s=70, marker="D", color="#0072B2", edgecolors="white", linewidths=1.2)
                    left = x > w - 160
                    ax.text(x + (-48 if left else 48), y + 75, mid, fontsize=8.5, color="white", fontweight="bold",
                            ha="right" if left else "left", bbox=dict(boxstyle="round,pad=0.2", fc="#0072B2", lw=0))
    fig.text(0.003, 1 - 0.12 / H, f"Scene understanding on held-out {d['scene']} (never seen in training)",
             fontsize=12, fontweight="bold", va="top")
    fig.text(0.003, 1 - 0.36 / H, "white circles: objects in the reference answer   ·   blue diamonds: objects the "
             "model named, at the pixel positions it wrote   ·   blue text: the model's answers",
             fontsize=9, color=MUTED, va="top")
    ax = fig.add_axes([0.003, 0.0, 0.994, (n_lines * line_h) / H])
    ax.set_axis_off()
    y = 1.0
    step = 1.0 / n_lines
    for b in blocks:
        for text, color, weight in b:
            ax.text(0.0, y, text, fontsize=9.4, color=color, fontweight=weight, va="top", transform=ax.transAxes)
            y -= step
        y -= step
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs-dir", type=Path, default=Path("storage/runs"))
    ap.add_argument("--suffix", default="_5ep")
    ap.add_argument("--image-root", type=Path, default=Path("storage/drivelm/nuscenes/samples"))
    ap.add_argument("--out-dir", type=Path, default=Path("assets"))
    args = ap.parse_args()
    args.out_dir.mkdir(exist_ok=True)
    behavior_accuracy(args.runs_dir, args.suffix, args.out_dir / "behavior_accuracy.png")
    val_loss(args.runs_dir, args.suffix, args.out_dir / "val_loss.png")
    scale_up(args.runs_dir, args.out_dir / "scale_up.png")
    if (args.out_dir / "demo.json").exists():
        demo(args.out_dir / "demo.json", args.image_root, args.out_dir)
        teaser(args.out_dir / "demo.json", args.image_root, args.runs_dir, args.suffix, args.out_dir / "teaser.png")
    if (args.out_dir / "scene_demo.json").exists():
        scene_demo(args.out_dir / "scene_demo.json", args.image_root, args.out_dir / "scene_demo.png")
    print(f"figures written to {args.out_dir}/")


if __name__ == "__main__":
    main()
