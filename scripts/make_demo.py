#!/usr/bin/env python3
"""Collect the answers shown in the README demo: every experiment's answer to the behavior question
of a few held-out keyframes, plus image_can's answers to a few other questions on the same keyframes.

    python scripts/make_demo.py                       # picks keyframes from <run>/eval_behavior.jsonl
    python scripts/make_demo.py --keyframes KF1 KF2   # or choose them

Run eval.py on the runs first. Writes assets/demo.json; scripts/make_figures.py draws it.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference import Runner  # noqa: E402
from utils import BehaviorScorer  # noqa: E402

RUNS = ["image_can", "can_text", "image_only", "can_swapped", "can_only"]
EXTRA = ["perception", "prediction", "planning"]  # one question of each for image_can


def pick(runs_dir: Path, suffix: str, n: int) -> list[str]:
    """Keyframes where both runs with the right CAN are exactly right and camera-only is wrong on
    speed, preferring different speed classes and some steering, so the panel shows variety."""
    ev = {e: {r["keyframe"]: r for r in map(json.loads, open(runs_dir / f"{e}{suffix}" / "eval_behavior.jsonl"))}
          for e in RUNS}
    cands = []
    for kf, r in ev["image_can"].items():
        ref = r["reference"]
        if r["prediction"] != ref or ev["can_text"][kf]["prediction"] != ref:
            continue
        if BehaviorScorer.parse(ev["image_only"][kf]["prediction"])[1] == BehaviorScorer.parse(ref)[1]:
            continue
        cands.append((BehaviorScorer.parse(ref), kf))
    chosen, seen_speed = [], set()
    for (_steer, speed), kf in sorted(cands, key=lambda c: (c[0][0] == "going straight", c[1])):
        if speed not in seen_speed:
            chosen.append(kf)
            seen_speed.add(speed)
        if len(chosen) == n:
            break
    return chosen


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs-dir", type=Path, default=Path("storage/runs"))
    ap.add_argument("--suffix", default="_5ep")
    ap.add_argument("--keyframes", nargs="*", default=None)
    ap.add_argument("-n", type=int, default=2, help="keyframes to pick when --keyframes is not given")
    ap.add_argument("--out", type=Path, default=Path("assets/demo.json"))
    args = ap.parse_args()

    kfs = args.keyframes or pick(args.runs_dir, args.suffix, args.n)
    val = Path(json.loads((args.runs_dir / f"image_can{args.suffix}" / "config.json").read_text())["args"]["data"]) / "val.jsonl"
    by_kf = {kf: {} for kf in kfs}
    for r in map(json.loads, open(val)):
        if r["keyframe"] in by_kf and r["category"] not in by_kf[r["keyframe"]]:
            by_kf[r["keyframe"]][r["category"]] = r

    demo = [{"keyframe": kf, "scene": recs["behavior"]["scene"], "images": recs["behavior"]["images"],
             "can": recs["behavior"]["can"], "behavior": {"question": recs["behavior"]["texts"][0]["user"],
                                                          "reference": recs["behavior"]["texts"][0]["assistant"],
                                                          "answers": {}},
             "other": []} for kf, recs in by_kf.items()]
    for e in RUNS:
        runner = Runner(args.runs_dir / f"{e}{args.suffix}")
        answers = runner.answer([by_kf[d["keyframe"]]["behavior"] for d in demo])
        for d, a in zip(demo, answers):
            d["behavior"]["answers"][e] = a
        if e == "image_can":
            for d in demo:
                recs = [by_kf[d["keyframe"]][c] for c in EXTRA if c in by_kf[d["keyframe"]]]
                for r, a in zip(recs, runner.answer(recs, max_new_tokens=160)):
                    d["other"].append({"category": r["category"], "question": r["texts"][0]["user"],
                                       "reference": r["texts"][0]["assistant"], "answer": a})
        del runner
        gc.collect()
        torch.cuda.empty_cache()
        print(f"{e}: done", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(demo, indent=1, ensure_ascii=False))
    print(f"wrote {args.out}: keyframes {kfs}")


if __name__ == "__main__":
    main()
