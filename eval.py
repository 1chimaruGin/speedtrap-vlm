#!/usr/bin/env python3
"""Generate answers on the held-out scenes and score them.

    python eval.py --run storage/runs/image_can_5ep                     # all 388 behavior questions
    python eval.py --run storage/runs/image_can_5ep --category planning --limit 200

Behavior answers have a fixed form, "The ego vehicle is <steering>. The ego vehicle is <speed>.",
with 5 steering classes (steering to the left / slightly to the left / going straight / slightly to
the right / to the right) and 5 speed classes (not moving / slowly / normal speed / fast / very fast).
They are scored by exact match and by the accuracy of each part. Other categories are free text;
for them the script reports exact match only, which is a lower bound.

Writes <run>/eval_<category>.jsonl (one line per question: reference, prediction) and
<run>/eval_<category>.json (the scores). Greedy decoding, batched.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from inference import Runner

STEER = ["steering to the left", "slightly steering to the left", "going straight",
         "slightly steering to the right", "steering to the right"]
SPEED = ["not moving", "driving slowly", "driving with normal speed", "driving fast", "driving very fast"]


def behavior_parts(text: str) -> tuple[str | None, str | None]:
    """(steering class, speed class) of a behavior answer, None where it does not parse."""
    t = text.lower()
    steer = next((s for s in sorted(STEER, key=len, reverse=True) if s in t), None)
    m = re.search(r"(not moving|driving very fast|driving fast|driving slowly|driving with normal speed)", t)
    return steer, (m.group(1) if m else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--category", default="behavior", choices=["behavior", "perception", "prediction", "planning"])
    ap.add_argument("--limit", type=int, default=0, help="first N questions of the category; 0 = all")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    args = ap.parse_args()

    runner = Runner(args.run, args.checkpoint)
    recs = [r for r in map(json.loads, open(runner.ds.jsonl)) if r["category"] == args.category]
    if args.limit:
        recs = recs[: args.limit]
    out_path = args.run / f"eval_{args.category}.jsonl"
    t0 = time.time()
    rows = []
    with open(out_path, "w") as f:
        for i in range(0, len(recs), args.batch_size):
            batch = recs[i: i + args.batch_size]
            for r, pred in zip(batch, runner.answer(batch, max_new_tokens=args.max_new_tokens)):
                row = {"id": r["id"], "keyframe": r["keyframe"], "question": r["texts"][0]["user"],
                       "reference": r["texts"][0]["assistant"], "prediction": pred}
                rows.append(row)
                f.write(json.dumps(row) + "\n")
            print(f"\r{len(rows)}/{len(recs)}", end="", flush=True)
    print()

    norm = lambda s: " ".join(s.lower().split())
    scores = {"run": str(args.run), "experiment": runner.experiment, "checkpoint": runner.checkpoint.name,
              "category": args.category, "questions": len(rows), "seconds": round(time.time() - t0, 1),
              "exact_match": sum(norm(r["reference"]) == norm(r["prediction"]) for r in rows) / len(rows)}
    if args.category == "behavior":
        parts = [(behavior_parts(r["reference"]), behavior_parts(r["prediction"])) for r in rows]
        scores["steering_accuracy"] = sum(ref[0] == pred[0] for ref, pred in parts) / len(rows)
        scores["speed_accuracy"] = sum(ref[1] == pred[1] for ref, pred in parts) / len(rows)
        scores["unparsed"] = sum(None in pred for _, pred in parts)
        # how far off the speed class is (0 = right, 1 = neighbouring class, ...)
        off = [abs(SPEED.index(ref[1]) - SPEED.index(pred[1])) for ref, pred in parts if ref[1] and pred[1]]
        scores["speed_within_one_class"] = sum(o <= 1 for o in off) / len(rows)
    (args.run / f"eval_{args.category}.json").write_text(json.dumps(scores, indent=1))
    print(json.dumps(scores, indent=1))


if __name__ == "__main__":
    main()
