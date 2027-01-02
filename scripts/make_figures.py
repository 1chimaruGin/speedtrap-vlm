#!/usr/bin/env python3
"""Draw the README figures from finished runs (CPU only, no model needed).

    python scripts/make_figures.py

Every figure is written twice, for GitHub's light and dark themes: assets/<name>.png and
assets/<name>_dark.png (the look is in scripts/figure_style.py).

    teaser              README header: front cameras, CAN, camera-only vs camera + CAN answer, headline numbers
    behavior_accuracy   the input ablation: speed / steering / whole-answer accuracy, against the majority guess
    scale_up            image_can at 384x224 / 512x288 / 512x288 for 10 epochs (needs those runs' evals)
    comma2k19           comma2k19 accuracy per question part: camera only, camera + CAN, + CAN history, against
                        the most common answer (needs eval.py --category comma2k19 on the runs)
    comma2k19_example   one comma2k19 keyframe and the model's four answers
    scene_demo (.jpg)   perception / prediction / planning answers on one keyframe (assets/scene_demo.json)
    demo_<n> (.jpg)     six cameras + CAN + every experiment's answer for one keyframe (assets/demo.json)

Reads storage/runs/<run>/{log.jsonl, eval_*.json[l]}, assets/demo.json (scripts/make_demo.py) and
assets/scene_demo.json (scripts/make_scene_demo.py).
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt  # noqa: E402
from figure_style import (  # noqa: E402
    THEMES,
    Theme,
    card,
    chip,
    hbar,
    heading,
    panel_title,
    plain_axes,
    ref_line,
    rounded_image,
    save,
    use,
    vbar,
    verdict,
)
from PIL import Image  # noqa: E402

from utils import BehaviorScorer, Comma2k19Scorer  # noqa: E402

# The five ablation experiments: name, and whether the model gets the real CAN signal (blue) or not (gray).
EXP = {
    "image_can": ("cameras + CAN encoder", True),
    "can_text": ("cameras + CAN as text", True),
    "can_only": ("CAN only", True),
    "image_only": ("cameras only", False),
    "can_swapped": ("cameras + wrong CAN", False),
}
CAM_GRID = [["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT"], ["CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"]]
norm = lambda text: " ".join(text.lower().split())  # noqa: E731
cam_name = lambda cam: cam.replace("CAM_", "").replace("_", " ").lower()  # noqa: E731


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path)]


def majority(values: list) -> float:
    return collections.Counter(values).most_common(1)[0][1] / len(values)


# ============================================================================ charts
def behavior_accuracy(runs: Path, suffix: str, out: Path, t: Theme):
    """The input ablation, three small multiples: speed class, steering class, whole answer."""
    scores = {e: read_json(runs / f"{e}{suffix}" / "eval_behavior.json") for e in EXP}
    order = sorted(EXP, key=lambda e: scores[e]["exact_match"])  # best at the top
    refs = [r["reference"] for r in read_jsonl(runs / f"image_can{suffix}" / "eval_behavior.jsonl")]
    parts = [BehaviorScorer.parse(r) for r in refs]
    base = {"speed_accuracy": majority([p[1] for p in parts]), "steering_accuracy": majority([p[0] for p in parts]),
            "exact_match": majority(refs)}

    fig = plt.figure(figsize=(12, 4.1))
    heading(fig, t, "Behavior accuracy: the CAN bus adds 30 points",
            f"{scores[order[0]]['questions']} held-out keyframes · greedy decoding · blue = the model gets the "
            "real CAN signal", x=0.012, y=0.985)
    panels = [("speed_accuracy", "Speed class"), ("steering_accuracy", "Steering class"),
              ("exact_match", "Whole answer exactly right")]
    left, width, gap = 0.17, 0.24, 0.04
    for k, (key, title) in enumerate(panels):
        ax = fig.add_axes([left + k * (width + gap), 0.11, width, 0.58])
        ax.set_xlim(0, 100)
        ax.set_ylim(len(order) - 0.35, -1.0)
        ax.set_xticks([0, 50, 100], ["0", "50", "100%"])
        ax.grid(axis="y", visible=False)
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="y", labelcolor=t.ink, labelsize=9.5)
        order_top = order[::-1]  # best first, at the top
        ax.set_yticks(range(len(order)), [EXP[e][0] for e in order_top] if k == 0 else [""] * len(order))
        for i, e in enumerate(order_top):
            v = scores[e][key] * 100
            hbar(ax, i, v, 15, t.blue if EXP[e][1] else t.gray)
            ax.text(v + 2, i, f"{v:.0f}%", va="center", fontsize=9, color=t.ink,
                    fontweight="semibold" if e == "image_can" else "normal")
        b = base[key] * 100
        ref_line(ax, t, b, len(order) - 0.45, -0.55)
        ax.text(b, -0.62, f"majority {b:.0f}%", fontsize=8, color=t.ink2, ha="center", va="bottom")
        panel_title(ax, t, title)
    save(fig, out, t)


def scale_up(runs: Path, out: Path, t: Theme):
    """image_can with sharper images, then twice the training: match F1, behavior, validation loss."""
    steps = [("image_can_5ep", "384×224\n5 epochs"), ("image_can_512_5ep", "512×288\n5 epochs"),
             ("image_can_512_10ep", "512×288\n10 epochs")]
    steps = [s for s in steps if (runs / s[0] / "eval_drivelm.json").exists()]
    if len(steps) < 2:
        return
    colors = t.ramp[-len(steps):]
    fig = plt.figure(figsize=(12, 4.1))
    heading(fig, t, "Scale-up: sharper images find objects 2.6× better",
            "image_can on the 388 held-out keyframes · darker = later step", x=0.012, y=0.985)
    panels = [("match_f1", "eval_drivelm.json", 1, "Object positions", "match F1 · 121 questions", "{:.1f}"),
              ("exact_match", "eval_behavior.json", 100, "Behavior", "exact match % · 388 questions", "{:.1f}")]
    for k, (key, fname, scale, title, sub, fmt) in enumerate(panels):
        ax = fig.add_axes([0.03 + k * 0.29, 0.14, 0.24, 0.52])
        vals = [read_json(runs / r / fname)[key] * scale for r, _ in steps]
        ax.set_xlim(-0.6, len(vals) - 0.4)
        ax.set_ylim(0, max(vals) * 1.22)
        ax.grid(axis="x", visible=False)
        ax.set_yticks([])
        ax.set_xticks(range(len(vals)), [label for _, label in steps])
        ax.tick_params(axis="x", labelcolor=t.ink2, labelsize=8.5)
        for i, v in enumerate(vals):
            vbar(ax, i, v, 34, colors[i])
            ax.text(i, v + max(vals) * 0.03, fmt.format(v), ha="center", va="bottom", fontsize=10.5,
                    color=t.ink, fontweight="semibold" if i == len(vals) - 1 else "normal")
        panel_title(ax, t, title, sub)
    ax = fig.add_axes([0.64, 0.14, 0.35, 0.52])
    for (r, label), color in zip(steps, colors):
        last = {rec["step"]: rec["val_loss"] for rec in read_jsonl(runs / r / "log.jsonl") if rec["kind"] == "val"}
        spe = read_json(runs / r / "config.json")["steps_per_epoch"]
        xs = [s / spe for s in sorted(last) if s > 0]
        ax.plot(xs, [last[s] for s in sorted(last) if s > 0], color=color, lw=2, label=label.replace("\n", ", "))
    ax.set_xlim(0, 10.2)
    ax.set_xticks([0, 2, 4, 6, 8, 10])
    ax.set_xlabel("epoch", fontsize=9)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", labelcolor=t.ink2)
    panel_title(ax, t, "Validation loss", "400 held-out questions")
    save(fig, out, t)


def comma2k19_parts(rows: list[dict]) -> dict[str, tuple[list, list]]:
    """part -> (references, predictions) as classes, for the comma2k19 chart."""
    by = collections.defaultdict(list)
    for r in rows:
        by[Comma2k19Scorer.KINDS[r["question"]]].append(r)
    beh = [(BehaviorScorer.parse(r["reference"]), BehaviorScorer.parse(r["prediction"])) for r in by["behavior_now"]]
    act = [(Comma2k19Scorer.parse_action(r["reference"]), Comma2k19Scorer.parse_action(r["prediction"]))
           for r in by["action_next"]]
    lead = [(Comma2k19Scorer.parse_lead(r["reference"])[0], Comma2k19Scorer.parse_lead(r["prediction"])[0])
            for r in by["lead_now"]]
    gap = [(Comma2k19Scorer.parse_gap(r["reference"]), Comma2k19Scorer.parse_gap(r["prediction"]))
           for r in by["gap_next"]]
    split = lambda pairs, i=None: ([p[0] if i is None else p[0][i] for p in pairs],  # noqa: E731
                                   [p[1] if i is None else p[1][i] for p in pairs])
    return {"steering": split(beh, 0), "speed": split(beh, 1), "vehicle ahead?": split(lead),
            "speed change": split(act, 0), "turn": split(act, 1), "gap to vehicle ahead": split(gap)}


COMMA_RUNS = [("comma2k19_image_only_1ep", "camera only"), ("comma2k19_image_can_1ep", "camera + CAN"),
              ("comma2k19_image_can_hist_1ep", "+ 3 s CAN history")]
COMMA_EXAMPLE_RUN = "comma2k19_image_can_1ep"  # the headline model, for comma2k19_example


def comma2k19(runs: Path, out: Path, t: Theme):
    """comma2k19: accuracy per answer part for each run, against always giving the most common answer."""
    runs_ok = [(r, label) for r, label in COMMA_RUNS if (runs / r / "eval_comma2k19.jsonl").exists()]
    if not runs_ok:
        return
    parts = {r: comma2k19_parts(read_jsonl(runs / r / "eval_comma2k19.jsonl")) for r, _ in runs_ok}
    first = parts[runs_ok[0][0]]
    n_kf = len({row["keyframe"] for row in read_jsonl(runs / runs_ok[0][0] / "eval_comma2k19.jsonl")})
    groups = [("NOW", ["steering", "speed", "vehicle ahead?"]),
              ("NEXT 3 SECONDS", ["speed change", "turn", "gap to vehicle ahead"])]
    color = {"camera only": t.gray, "camera + CAN": t.blue, "+ 3 s CAN history": t.orange}

    step = 0.32 if len(runs_ok) < 3 else 0.27  # bar spacing inside a row
    fig = plt.figure(figsize=(12, 5.2 if len(runs_ok) < 3 else 5.8))
    title = ("comma2k19: CAN carries the car's motion, the camera sees the car ahead" if len(runs_ok) > 2
             else "comma2k19: well above the most common answer; history adds nothing")
    heading(fig, t, title,
            f"{n_kf:,} keyframes from 18 held-out highway drives · 1 front camera · questions written from the "
            "car's own signals and radar", x=0.012, y=0.985)
    ax = fig.add_axes([0.2, 0.06, 0.72, 0.69])
    rows, y = [], 0.0  # (y, name) with a gap and a header between the groups
    headers = []
    for group, names in groups:
        headers.append((y - 0.75, group))
        for name in names:
            rows.append((y, name))
            y += 1
        y += 0.9
    ax.set_xlim(0, 100)
    ax.set_ylim(y - 0.6, -1.05)
    ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax.grid(axis="y", visible=False)
    ax.spines["bottom"].set_visible(False)
    ax.set_yticks([r[0] for r in rows], [r[1] for r in rows])
    ax.tick_params(axis="y", labelcolor=t.ink, labelsize=9.5)
    for hy, group in headers:
        ax.text(-0.25, hy, group, transform=ax.get_yaxis_transform(), fontsize=8, color=t.ink2,
                fontweight="semibold", ha="left", va="center")
    for yc, name in rows:
        refs, _ = first[name]
        base = majority(refs) * 100
        for j, (r, label) in enumerate(runs_ok):
            ref, pred = parts[r][name]
            acc = sum(a == b for a, b in zip(ref, pred)) / len(ref) * 100
            yy = yc + (j - (len(runs_ok) - 1) / 2) * step
            hbar(ax, yy, acc, 10 if len(runs_ok) > 2 else 11, color[label])
            lx = base if acc <= base < acc + 1.5 else acc  # don't write over the baseline tick
            ax.text(lx + 0.8, yy, f"{acc:.1f}", va="center", fontsize=8.5, color=t.ink)
        ref_line(ax, t, base, yc - 0.4, yc + 0.4)
    # legend, one row under the subtitle
    lx, ly = 0.012, 0.83
    for _, label in runs_ok:
        fig.patches.append(plt.Rectangle((lx, ly - 0.012), 0.018, 0.024, transform=fig.transFigure, fc=color[label],
                                         ec="none"))
        fig.text(lx + 0.024, ly, label, fontsize=9, color=t.ink2, va="center")
        lx += 0.04 + len(label) * 0.0068
    fig.lines.append(plt.Line2D([lx, lx + 0.02], [ly, ly], transform=fig.transFigure, color=t.ink2, lw=1.3,
                                ls=(0, (4, 3))))
    fig.text(lx + 0.026, ly, "always the most common answer", fontsize=9, color=t.ink2, va="center")
    save(fig, out, t)


# ============================================================================ photos with answers
def comma2k19_example(runs: Path, data: Path, out: Path, t: Theme):
    """One comma2k19 keyframe and the model's answers. Picked without looking at any answer: the first
    scored keyframe where the car slows down behind a vehicle (it has all four question kinds)."""
    run = runs / COMMA_EXAMPLE_RUN
    if not (run / "eval_comma2k19.jsonl").exists():
        return
    rows = read_jsonl(run / "eval_comma2k19.jsonl")
    by_kf = collections.defaultdict(dict)
    for r in rows:
        by_kf[r["keyframe"]][Comma2k19Scorer.KINDS[r["question"]]] = r
    kf, qa = next((k, q) for k, q in by_kf.items() if len(q) == 4 and "slow down" in q["action_next"]["reference"])
    rec = next(r for r in map(json.loads, open(data / "val.jsonl")) if r["keyframe"] == kf)
    image_root = Path(read_json(data / "manifest.json")["image_root"])

    fig = plt.figure(figsize=(12, 4.8))
    iw = 4.8 * 4 / 3 / 12  # the frames are 640x480
    ax = fig.add_axes([0.0, 0.0, iw, 1.0])
    rounded_image(ax, Image.open(image_root / rec["images"][0]).convert("RGB"), radius=0.03)
    c = rec["can"]
    chip(ax, t, 0.03, 0.955, "front camera · held-out drive")
    chip(ax, t, 0.5, 0.05, f"CAN  {c['speed_kmh']:.0f} km/h · {c['accel']:+.1f} m/s² · steer {c['steer']:+.2f} rad",
         fc=t.blue, ha="center", va="bottom", mono=True)
    ax = plain_axes(fig, [iw + 0.015, 0.0, 1 - iw - 0.015, 1.0])
    order = [("NOW", "behavior_now"), ("NOW", "lead_now"), ("NEXT 3 SECONDS", "action_next"),
             ("NEXT 3 SECONDS", "gap_next")]
    gap = 0.02
    h, y = (1 - 3 * gap) / 4, 1.0 + gap
    for when, kind in order:
        r = qa[kind]
        ok = norm(r["prediction"]) == norm(r["reference"])
        y -= h + gap
        card(ax, t, 0.0, y, 1.0, h, radius=0.03)
        ax.text(0.03, y + h - 0.04, when, fontsize=7, color=t.ink2, fontweight="semibold", va="center")
        verdict(ax, t, 0.97, y + h - 0.045, ok, size=7)
        ax.text(0.03, y + h - 0.095, r["question"], fontsize=8.8, color=t.ink, fontweight="semibold", va="center")
        ax.text(0.03, y + h - 0.155, r["prediction"], fontsize=8.8, color=t.ink, va="center")
        if not ok:
            ax.text(0.03, y + h - 0.205, f"reference: {r['reference']}", fontsize=8, color=t.ink2, va="center")
    save(fig, out, t)


def teaser(demo_json: Path, image_root: Path, runs: Path, suffix: str, out: Path, t: Theme, which: int = 1):
    """README header: the three front cameras with the CAN reading, the camera-only vs camera + CAN
    answers, and the behavior accuracy of the three models that tell the story."""
    d = read_json(demo_json)[which]
    by_cam = {p.split("/")[0]: p for p in d["images"]}
    exact = {e: read_json(runs / f"{e}{suffix}" / "eval_behavior.json")["exact_match"] * 100
             for e in ("image_only", "can_swapped", "image_can")}
    fig = plt.figure(figsize=(12, 5.9))
    W, H = fig.get_size_inches()
    gap = 0.008
    w = (1 - 2 * gap) / 3
    h = w * W / H * 9 / 16
    for j, cam in enumerate(["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT"]):
        ax = fig.add_axes([j * (w + gap), 1 - h, w, h])
        im = Image.open(image_root / by_cam[cam]).convert("RGB").resize((960, 540), Image.LANCZOS)
        rounded_image(ax, im)
        chip(ax, t, 0.035, 0.93, cam_name(cam))
        if cam == "CAM_FRONT":
            c = d["can"]
            chip(ax, t, 0.5, 0.06, f"CAN  {c['speed_kmh']:.0f} km/h · {c['accel']:+.2f} m/s² · steer "
                 f"{c['steer']:+.2f} rad", fc=t.blue, ha="center", va="bottom", mono=True)

    ax = plain_axes(fig, [0.0, 0.0, 0.62, 1 - h - 0.04])
    ref = d["behavior"]["reference"]
    rows = [("QUESTION", "Predict the behavior of the ego vehicle.", None),
            ("CAMERAS ONLY", d["behavior"]["answers"]["image_only"], None),
            ("CAMERAS + CAN", d["behavior"]["answers"]["image_can"], None)]
    ch, y = 0.27, 1.0
    for who, text, _ in rows:
        y -= ch + 0.045
        card(ax, t, 0.0, y, 1.0, ch, radius=0.03)
        ax.text(0.022, y + ch * 0.7, who, fontsize=7.5, color=t.blue if who == "CAMERAS + CAN" else t.ink2,
                fontweight="semibold", va="center")
        ax.text(0.022, y + ch * 0.32, text, fontsize=10.5, color=t.ink, va="center")
        if who != "QUESTION":
            verdict(ax, t, 0.978, y + ch * 0.32, text == ref)

    ax = fig.add_axes([0.79, 0.08, 0.19, 1 - h - 0.30])
    labels = [("image_only", "cameras only", t.gray), ("can_swapped", "+ wrong CAN", t.gray),
              ("image_can", "+ CAN", t.blue)]
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.6, 2.6)
    ax.set_xticks([])
    ax.grid(False)
    ax.spines["bottom"].set_visible(False)
    ax.set_yticks(range(3), [label for _, label, _ in labels])
    ax.tick_params(axis="y", labelcolor=t.ink, labelsize=9.5)
    for i, (e, _, color) in enumerate(labels):
        hbar(ax, i, exact[e], 18, color, radius_px=6)
        ax.text(exact[e] + 3, i, f"{exact[e]:.0f}%", va="center", fontsize=12 if i == 2 else 10.5, color=t.ink,
                fontweight="semibold" if i == 2 else "normal")
    panel_title(ax, t, "Behavior answers exactly right", "388 held-out keyframes")
    save(fig, out, t)


OBJ_TAG = r"<(c\d+),(CAM_[A-Z_]+),([\d.]+),([\d.]+)>"


GRID_GAP = 0.006  # between cameras, as a fraction of the figure width


def grid_height(width_in: float) -> float:
    """Height in inches of the two-row camera grid that keeps the 16:9 images undistorted."""
    return 2 * width_in * (1 - 2 * GRID_GAP) / 3 * 9 / 16 + GRID_GAP * width_in


def camera_grid(fig, t: Theme, image_root: Path, images: list[str], top: float, height: float,
                draw=None) -> None:
    """Six cameras in two rows (front row, back row), rounded; draw(ax, cam, w, h) adds marks.
    height: of the grid as a fraction of the figure height (use grid_height)."""
    by_cam = {p.split("/")[0]: p for p in images}
    gap = GRID_GAP
    w = (1 - 2 * gap) / 3
    W, H = fig.get_size_inches()
    vgap = gap * W / H
    ch = (height - vgap) / 2
    for i, row in enumerate(CAM_GRID):
        for j, cam in enumerate(row):
            ax = fig.add_axes([j * (w + gap), top - (i + 1) * ch - i * vgap, w, ch])
            im = Image.open(image_root / by_cam[cam]).convert("RGB")
            iw, ih = im.size
            rounded_image(ax, im.resize((800, 450), Image.LANCZOS), radius=0.04)
            ax.images[0].set_extent([0, iw, ih, 0])
            ax.set_xlim(0, iw)
            ax.set_ylim(ih, 0)
            chip(ax, t, 0.03, 0.93, cam_name(cam))
            if draw:
                draw(ax, cam, iw, ih)


def scene_demo(demo_json: Path, image_root: Path, out: Path, t: Theme):
    """Six cameras with the reference objects (white rings) and the objects the model named (blue
    diamonds), then each question as a card: reference and the model's answer."""
    d = read_json(demo_json)
    model_objs = []
    for q in d["qa"]:
        if q["question"].startswith("What are the important objects"):
            model_objs = [(m[0], m[1], float(m[2]), float(m[3])) for m in re.findall(OBJ_TAG, q["answer"])]
    short = lambda text: re.sub(OBJ_TAG, lambda m: m.group(1), text)  # noqa: E731

    wrap = 135
    cards = []
    for q in d["qa"]:
        qs = textwrap.wrap(short(q["question"]), wrap)
        ref = textwrap.wrap(short(q["reference"]), wrap)
        ans = textwrap.wrap(short(q["answer"]), wrap)
        cards.append((q, qs, ref, ans))
    line, pad = 0.19, 0.42  # inches
    card_h = [pad + line * (len(qs) + len(ref) + len(ans)) + 0.12 for _, qs, ref, ans in cards]
    W, head = 12, 0.95
    img_h = grid_height(W)
    H = head + img_h + 0.2 + sum(card_h) + 0.12 * len(cards)
    fig = plt.figure(figsize=(W, H))
    heading(fig, t, f"Scene understanding on held-out {d['scene']}",
            "white rings: objects in the reference answer · blue diamonds: objects the model named, at the pixel "
            "positions it wrote", x=0.004, y=1 - 0.05 / H)
    fig.texts[-1].set_position((0.004, 1 - 0.5 / H))

    def draw(ax, cam, iw, ih):
        for o in d["objects"]:
            if o["camera"] == cam:
                ax.scatter([o["x"]], [o["y"]], s=380, facecolors="none", edgecolors="white", linewidths=2.4, zorder=5)
                left = o["x"] > iw - 180
                ax.text(o["x"] + (-46 if left else 46), o["y"] - 46, o["id"], fontsize=8, color="#1f2328",
                        fontweight="semibold", ha="right" if left else "left", zorder=6,
                        bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.6", fc="white", lw=0))
        for mid, mcam, x, y in model_objs:
            if mcam == cam:
                ax.scatter([x], [y], s=80, marker="D", color=t.blue, edgecolors="white", linewidths=1.4, zorder=7)
                left = x > iw - 180
                ax.text(x + (-46 if left else 46), y + 70, mid, fontsize=8, color="white", fontweight="semibold",
                        ha="right" if left else "left", zorder=8,
                        bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.6", fc=t.blue, lw=0))

    camera_grid(fig, t, image_root, d["images"], 1 - head / H, img_h / H, draw)
    y = 1 - (head + img_h + 0.2) / H
    for (q, qs, ref, ans), ch in zip(cards, card_h):
        ax = plain_axes(fig, [0.0, y - ch / H, 1.0, ch / H])
        card(ax, t, 0, 0, 1, 1, radius=0.08 / ch * 0.4)
        yy = 1 - 0.2 / ch
        ax.text(0.012, yy, q["category"].upper(), fontsize=7.5, color=t.ink2, fontweight="semibold", va="center")
        verdict(ax, t, 0.988, yy, norm(q["answer"]) == norm(q["reference"]), size=7.5)
        yy -= 0.24 / ch
        for chunk, color, weight, prefix in ((qs, t.ink, "semibold", ""), (ref, t.ink2, "normal", "reference  "),
                                             (ans, t.ink, "normal", "model  ")):
            for k, text in enumerate(chunk):
                ax.text(0.012, yy, (prefix if k == 0 else "") + text, fontsize=9, color=color, fontweight=weight,
                        va="center")
                yy -= line / ch
        y -= (ch + 0.12) / H
    save(fig, out, t, dpi=150)


def demo(demo_json: Path, image_root: Path, out_dir: Path, t: Theme):
    """Six cameras, the CAN reading, and every ablation experiment's answer to the behavior question."""
    for n, d in enumerate(read_json(demo_json), 1):
        W, head, rows_h = 12, 0.95, 0.42
        img_h = grid_height(W)
        H = head + img_h + 0.25 + rows_h * (len(EXP) + 1) + 0.3
        fig = plt.figure(figsize=(W, H))
        c = d["can"]
        heading(fig, t, f"Held-out {d['scene']}: \"{d['behavior']['question']}\"",
                f"CAN: {c['speed_kmh']:.1f} km/h · {c['accel']:+.2f} m/s² · yaw rate {c['yaw_rate']:+.3f} rad/s · "
                f"steering {c['steer']:+.2f} rad", x=0.004, y=1 - 0.05 / H)
        fig.texts[-1].set_position((0.004, 1 - 0.5 / H))
        camera_grid(fig, t, image_root, d["images"], 1 - head / H, img_h / H)
        ref = d["behavior"]["reference"]
        ax = plain_axes(fig, [0.0, 0.0, 1.0, (rows_h * (len(EXP) + 1) + 0.3) / H])
        card(ax, t, 0, 0, 1, 1, radius=0.02)
        step = 1 / (len(EXP) + 1.6)
        yy = 1 - step * 0.8
        ax.text(0.012, yy, "REFERENCE", fontsize=7.5, color=t.ink2, fontweight="semibold", va="center")
        ax.text(0.2, yy, ref, fontsize=9.5, color=t.ink2, va="center")
        for e, (label, _) in EXP.items():
            yy -= step
            a = d["behavior"]["answers"][e]
            ax.text(0.012, yy, label, fontsize=9.5, color=t.ink, fontweight="semibold", va="center")
            ax.text(0.2, yy, a, fontsize=9.5, color=t.ink, va="center")
            verdict(ax, t, 0.988, yy, a == ref, size=7.5)
        save(fig, out_dir / f"demo_{n}.jpg", t, dpi=150)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs-dir", type=Path, default=Path("storage/runs"))
    ap.add_argument("--suffix", default="_5ep")
    ap.add_argument("--image-root", type=Path, default=Path("storage/drivelm/nuscenes/samples"))
    ap.add_argument("--comma2k19", type=Path, default=Path("storage/comma2k19"), help="data/build_comma2k19.py output")
    ap.add_argument("--out-dir", type=Path, default=Path("assets"))
    ap.add_argument("--only", nargs="*", default=None, help="draw only these figures, e.g. --only teaser comma2k19")
    args = ap.parse_args()
    args.out_dir.mkdir(exist_ok=True)
    o, r = args.out_dir, args.runs_dir
    figures = {
        "behavior_accuracy": lambda t: behavior_accuracy(r, args.suffix, o / "behavior_accuracy.png", t),
        "scale_up": lambda t: scale_up(r, o / "scale_up.png", t),
        "comma2k19": lambda t: comma2k19(r, o / "comma2k19.png", t),
        "comma2k19_example": lambda t: comma2k19_example(r, args.comma2k19, o / "comma2k19_example.png", t),
        "teaser": lambda t: (o / "demo.json").exists() and teaser(o / "demo.json", args.image_root, r, args.suffix,
                                                                  o / "teaser.png", t),
        "demo": lambda t: (o / "demo.json").exists() and demo(o / "demo.json", args.image_root, o, t),
        "scene_demo": lambda t: (o / "scene_demo.json").exists() and scene_demo(o / "scene_demo.json",
                                                                                args.image_root, o / "scene_demo.jpg", t),
    }
    for name, draw in figures.items():
        if args.only and name not in args.only:
            continue
        for t in THEMES:
            use(t)
            draw(t)
        print(f"  {name}")
    print(f"figures written to {o}/ (light and _dark)")


if __name__ == "__main__":
    main()
