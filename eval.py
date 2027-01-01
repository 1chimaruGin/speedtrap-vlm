#!/usr/bin/env python3
"""Generate answers on the held-out scenes and score them.

    python eval.py --run storage/runs/image_can_5ep                     # all 388 behavior questions
    python eval.py --run storage/runs/image_can_5ep --category planning --limit 200
    python eval.py --run storage/runs/image_can_5ep --category drivelm  # DriveLM-style scores, 2807 questions
    python eval.py --run storage/runs/comma2k19_image_can_1ep --category comma2k19  # 1000 keyframes

behavior  exact match, plus steering and speed accuracy (utils.BehaviorScorer)
perception, prediction, planning
          exact match only, a lower bound for free text (utils.ExactMatchScorer)
drivelm   the questions DriveLM's challenge scores, scored its way (utils.DriveLMScorer):
          accuracy on behavior, moving-status and yes/no questions, BLEU/ROUGE-L/CIDEr on the
          important-objects answers, coordinate-match F1 on the object-list answers, and, in place
          of the GPT judge, language metrics on the planning questions
comma2k19 a comma2k19 run's questions (utils.Comma2k19Scorer): per question kind ("now": behavior,
          vehicle ahead; "next": speed change and turn, gap to the vehicle ahead), per answer part,
          with majority baselines. --keyframes spreads the questions over every val drive.

Writes <run>/eval_<category>.jsonl (one line per question: reference, prediction) and
<run>/eval_<category>.json (the scores). Greedy decoding, batched. With --wandb the scores and the
answers also go to the run's W&B run (utils/tracking.py).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from inference import Runner
from utils import BehaviorScorer, Comma2k19Scorer, DriveLMScorer, ExactMatchScorer
from utils.tracking import PROJECT, Tracker

CATEGORIES = ["behavior", "perception", "prediction", "planning", "drivelm", "comma2k19"]
RAW_QA = Path("storage/drivelm/QA_dataset_nus/v1_1_train_nus.json")


class Evaluator:
    """Answers a scorer's questions with a trained run, then scores and saves the answers."""

    def __init__(self, runner: Runner, scorer: ExactMatchScorer, batch_size: int = 8, max_new_tokens: int | None = None):
        self.runner = runner
        self.scorer = scorer
        self.batch_size = batch_size
        self.max_new_tokens = max_new_tokens or scorer.max_new_tokens

    @staticmethod
    def make_scorer(category: str, val_jsonl: str | Path, raw_qa: Path = RAW_QA,
                    keyframes: int = 1000) -> ExactMatchScorer:
        if category == "comma2k19":
            return Comma2k19Scorer(keyframes)
        if category == "drivelm":
            return DriveLMScorer(raw_qa, val_jsonl)
        if category == "behavior":
            return BehaviorScorer()
        return ExactMatchScorer(category)

    def run(self, run_dir: Path, limit: int = 0, tracker: Tracker | None = None) -> dict:
        """Answer, score, write eval_<category>.jsonl / .json into run_dir (and to the tracker);
        return the scores."""
        val = [json.loads(line) for line in open(self.runner.ds.jsonl)]
        records = self.scorer.select(val)
        if limit:
            records = records[:limit]
        start = time.time()
        rows = self.answer_all(records, run_dir / f"eval_{self.scorer.category}.jsonl")
        result = {"run": str(run_dir), "experiment": self.runner.experiment,
                  "checkpoint": self.runner.checkpoint.name, "category": self.scorer.category,
                  "questions": len(rows), "seconds": round(time.time() - start, 1), **self.scorer.score(rows)}
        (run_dir / f"eval_{self.scorer.category}.json").write_text(json.dumps(result, indent=1))
        if tracker is not None:
            tracker.log_eval(result, rows)
        return result

    def answer_all(self, records: list[dict], out_path: Path) -> list[dict]:
        """Answer every record in batches; write one row per question to out_path as it goes."""
        rows = []
        with open(out_path, "w") as f:
            for i in range(0, len(records), self.batch_size):
                batch = records[i: i + self.batch_size]
                for r, prediction in zip(batch, self.runner.answer(batch, max_new_tokens=self.max_new_tokens)):
                    row = {"id": r["id"], "keyframe": r["keyframe"], "category": r["category"],
                           "question": r["texts"][0]["user"], "reference": r["texts"][0]["assistant"],
                           "prediction": prediction, **self.scorer.row_extras(r)}
                    rows.append(row)
                    f.write(json.dumps(row) + "\n")
                print(f"\r{len(rows)}/{len(records)}", end="", flush=True)
        print()
        return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--category", default="behavior", choices=CATEGORIES)
    ap.add_argument("--raw-qa", type=Path, default=RAW_QA,
                    help="DriveLM's QA file, for --category drivelm (it holds the important objects)")
    ap.add_argument("--limit", type=int, default=0, help="first N questions of the category; 0 = all")
    ap.add_argument("--keyframes", type=int, default=1000,
                    help="for --category comma2k19: questions of N keyframes spread over val; 0 = all")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=None, help="default 96; 256 for drivelm; 48 for comma2k19")
    ap.add_argument("--wandb", action="store_true", help="also log the scores and answers to the run's W&B run")
    ap.add_argument("--wandb-project", default=PROJECT)
    ap.add_argument("--wandb-entity", default=None)
    args = ap.parse_args()

    runner = Runner(args.run, args.checkpoint)
    scorer = Evaluator.make_scorer(args.category, runner.ds.jsonl, args.raw_qa, args.keyframes)
    tracker = Tracker(args.run, args.wandb and not args.limit, project=args.wandb_project, entity=args.wandb_entity)
    result = Evaluator(runner, scorer, args.batch_size, args.max_new_tokens).run(args.run, args.limit, tracker)
    tracker.finish()
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
