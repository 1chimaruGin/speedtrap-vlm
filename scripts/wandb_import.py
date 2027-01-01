#!/usr/bin/env python3
"""Copy finished runs into Weights & Biases from what they wrote to disk (CPU only, no model).

    python scripts/wandb_import.py                 # every run that has a config in configs/
    python scripts/wandb_import.py --dry-run       # show what would be imported
    python scripts/wandb_import.py --force         # import again runs that already have a W&B run

For each configs/<group>/<name>.yaml whose output_dir holds a run, this logs the run's config.json as
the W&B config, every train and validation record of log.jsonl, and every eval_<category>.json
(scores in the summary, answers as a table), in the W&B group <group>. The W&B run id is saved in
the run folder (wandb_run.json), so later eval.py --wandb results join the same run.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from train import load_config  # noqa: E402
from utils.tracking import ID_FILE, PROJECT, Tracker  # noqa: E402

HEADLINE = "image_can_512_10ep"


def read_log(path: Path) -> list[dict]:
    """train and val records; for a step logged twice (a resumed run), the last one."""
    last: dict[tuple, dict] = {}
    for line in path.read_text().splitlines():
        rec = json.loads(line)
        if rec.get("kind") in ("train", "val"):
            last[(rec["step"], rec["kind"])] = rec
    return [last[k] for k in sorted(last, key=lambda k: (k[0], k[1] == "val"))]


def runs_from_configs() -> list[tuple[Path, Path]]:
    """(config file, run folder) for every config whose run folder has a log."""
    out = []
    for cfg_path in sorted((ROOT / "configs").rglob("*.yaml")):
        cfg = load_config(cfg_path)
        run_dir = ROOT / (cfg.get("output_dir") or f"storage/runs/{cfg['experiment']}")
        if (run_dir / "log.jsonl").exists() and (run_dir / "config.json").exists():
            out.append((cfg_path, run_dir))
    return out


def import_run(cfg_path: Path, run_dir: Path, project: str, entity: str | None) -> str:
    config = json.loads((run_dir / "config.json").read_text())
    config["config_file"] = str(cfg_path.relative_to(ROOT))
    config["imported_from_logs"] = True
    tags = [config["args"]["experiment"], cfg_path.parent.name] + (["headline"] if run_dir.name == HEADLINE else [])
    tracker = Tracker(run_dir, True, project=project, entity=entity, config=config, group=cfg_path.parent.name,
                      tags=tags)
    for rec in read_log(run_dir / "log.jsonl"):
        tracker.log(rec)
    vals = [r for r in read_log(run_dir / "log.jsonl") if r["kind"] == "val"]
    if vals:
        best = min(vals, key=lambda r: r["val_loss"])
        tracker.run.summary.update({"val/best_loss": best["val_loss"], "val/best_step": best["step"],
                                    "val/final_loss": vals[-1]["val_loss"]})
    for result_path in sorted(run_dir.glob("eval_*.json")):
        result = json.loads(result_path.read_text())
        answers = result_path.with_suffix(".jsonl")
        rows = [json.loads(line) for line in answers.read_text().splitlines()] if answers.exists() else None
        tracker.log_eval(result, rows)
    url = tracker.run.url
    tracker.finish()
    return url


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--project", default=PROJECT)
    ap.add_argument("--entity", default=None, help="W&B user or team; default: your default entity")
    ap.add_argument("--force", action="store_true", help="import again runs that already have wandb_run.json")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    for cfg_path, run_dir in runs_from_configs():
        name = f"{cfg_path.parent.name}/{run_dir.name}"
        if (run_dir / ID_FILE).exists() and not args.force:
            print(f"{name}: already in W&B ({json.loads((run_dir / ID_FILE).read_text())['url']}), skipped")
            continue
        evals = sorted(p.stem.removeprefix("eval_") for p in run_dir.glob("eval_*.json"))
        if args.dry_run:
            print(f"{name}: {len(read_log(run_dir / 'log.jsonl'))} log records, evals {evals or 'none'}")
            continue
        if args.force:
            (run_dir / ID_FILE).unlink(missing_ok=True)
        print(f"{name}: {import_run(cfg_path, run_dir, args.project, args.entity)}", flush=True)


if __name__ == "__main__":
    main()
