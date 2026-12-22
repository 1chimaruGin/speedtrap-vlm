#!/usr/bin/env python3
"""Collect the answers for the README scene-understanding demo: one held-out keyframe, several
perception / prediction / planning questions about the objects in it, answered by one run.

    python scripts/make_scene_demo.py                         # image_can_512_10ep, keyframe chosen by rule
    python scripts/make_scene_demo.py --keyframe KF --run storage/runs/can_text_5ep

The keyframe is chosen without looking at any model answer: the held-out keyframe whose "important
objects" answer names the most objects, ties broken by how many of them are in the three front
cameras, then by keyframe id. Writes assets/scene_demo.json; scripts/make_figures.py draws it.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference import Runner  # noqa: E402

OBJ = re.compile(r"<(c\d+),(CAM_[A-Z_]+),([\d.]+),([\d.]+)>")
FRONT = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT")
# question templates, in display order; {o} = the focus object
KEYFRAME_QUESTIONS = ["What are the important objects in the current scene?"]
OBJECT_QUESTIONS = ["What is the moving status of object {o}?", "What is the future state of {o}?",
                    "Would {o} be in the moving direction of the ego vehicle?",
                    "What actions could the ego vehicle take based on {o}?"]
END_QUESTIONS = ["What is the target action of the ego vehicle?",
                 "In this scenario, what are safe actions to take for the ego vehicle?"]


def important_objects(recs: list[dict]) -> list[tuple]:
    for r in recs:
        if r["texts"][0]["user"].startswith(KEYFRAME_QUESTIONS[0]):
            seen = []
            for m in OBJ.finditer(r["texts"][0]["assistant"]):
                if m.group(0) not in [s[0] for s in seen]:
                    seen.append((m.group(0), m.group(1), m.group(2), float(m.group(3)), float(m.group(4))))
            return seen
    return []


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", type=Path, default=Path("storage/runs/image_can_512_10ep"))
    ap.add_argument("--keyframe", default=None)
    ap.add_argument("--out", type=Path, default=Path("assets/scene_demo.json"))
    args = ap.parse_args()

    runner = Runner(args.run)
    by_kf = defaultdict(list)
    for r in map(json.loads, open(runner.ds.jsonl)):
        by_kf[r["keyframe"]].append(r)
    if args.keyframe:
        kf = args.keyframe
    else:
        def score(k):
            objs = important_objects(by_kf[k])
            return (len(objs), sum(o[2] in FRONT for o in objs), k)
        kf = max(by_kf, key=score)
    recs = by_kf[kf]
    objs = important_objects(recs)
    # focus object: the first important object in a front camera (else the first one)
    focus = next((o for o in objs if o[2] in FRONT), objs[0])

    chosen = []
    for template in KEYFRAME_QUESTIONS + OBJECT_QUESTIONS + END_QUESTIONS:
        prefix = template.format(o=focus[0])
        r = next((r for r in recs if r["texts"][0]["user"].startswith(prefix)), None)
        if r is not None:
            chosen.append(r)
    answers = runner.answer(chosen, max_new_tokens=200)
    demo = {"run": str(args.run), "experiment": runner.experiment, "checkpoint": runner.checkpoint.name,
            "keyframe": kf, "scene": recs[0]["scene"], "images": recs[0]["images"], "can": recs[0]["can"],
            "objects": [{"tag": o[0], "id": o[1], "camera": o[2], "x": o[3], "y": o[4]} for o in objs],
            "focus": focus[0],
            "qa": [{"category": r["category"], "question": r["texts"][0]["user"],
                    "reference": r["texts"][0]["assistant"], "answer": a} for r, a in zip(chosen, answers)]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(demo, indent=1, ensure_ascii=False))
    print(f"keyframe {kf} ({demo['scene']}): {len(objs)} important objects, focus {focus[0]}")
    for q in demo["qa"]:
        print(f"\n[{q['category']}] {q['question']}\n  ref:   {q['reference']}\n  model: {q['answer']}")


if __name__ == "__main__":
    main()
