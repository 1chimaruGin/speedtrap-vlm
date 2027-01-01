"""Experiment tracking with Weights & Biases, optional (train.py --wandb, eval.py --wandb).

Every run already writes log.jsonl, config.json and eval_*.json into its folder; the Tracker mirrors
them to W&B. A run folder remembers its W&B run in wandb_run.json, so a resumed training run, a
later eval.py and scripts/wandb_import.py all write to the same W&B run.

Charts use the logged "step" (optimizer steps) as their x-axis instead of W&B's own step counter.
A resumed run logs steps it already logged before the pause, which W&B's counter would refuse.

    tracker = Tracker(run_dir, enabled=True, config=json.load(open(run_dir / "config.json")))
    tracker.log({"kind": "train", "step": 10, "loss": 0.9, "lr": 2e-5})   # a log.jsonl record
    tracker.log_eval(scores, rows)                                        # eval.py's result and answers
    tracker.finish()
"""
from __future__ import annotations

import json
from pathlib import Path

PROJECT = "speedtrap-vlm"
ID_FILE = "wandb_run.json"
_NOT_METRICS = {"kind", "time", "step", "run", "experiment", "checkpoint", "category", "seconds_per_question"}


def metrics_from_log(rec: dict) -> dict:
    """A log.jsonl record as W&B metrics: train/*, val/*, plus step and epoch. {} for other kinds."""
    kind = rec.get("kind")
    if kind == "train":
        out = {f"train/{k}": v for k, v in rec.items() if k not in _NOT_METRICS | {"epoch"}}
        if "epoch" in rec:
            out["epoch"] = rec["epoch"]
    elif kind == "val":
        out = {("val/loss" if k == "val_loss" else f"val/{k.removeprefix('val_')}"): v
               for k, v in rec.items() if k not in _NOT_METRICS}
    else:
        return {}
    return {"step": rec["step"], **out}


def flatten_eval(result: dict) -> dict:
    """eval.py's scores as eval/<category>/<metric>, nested dicts joined with '/'; numbers only."""
    prefix = f"eval/{result['category']}"
    out = {}

    def walk(d: dict, path: str):
        for k, v in d.items():
            if k in _NOT_METRICS:
                continue
            if isinstance(v, dict):
                walk(v, f"{path}/{k}")
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                out[f"{path}/{k}"] = v

    walk(result, prefix)
    return out


class Tracker:
    """A W&B run for one run folder, or a no-op when enabled=False."""

    def __init__(self, run_dir: Path, enabled: bool, project: str = PROJECT, entity: str | None = None,
                 config: dict | None = None, group: str | None = None, tags: list[str] | None = None,
                 job_type: str = "train"):
        self.run = None
        if not enabled:
            return
        import wandb

        id_file = Path(run_dir) / ID_FILE
        saved = json.loads(id_file.read_text()) if id_file.exists() else {}
        self.run = wandb.init(project=saved.get("project", project), entity=saved.get("entity", entity),
                              id=saved.get("id"), resume="allow", name=Path(run_dir).name, group=group,
                              tags=tags, config=config, job_type=job_type, dir=str(run_dir))
        for pattern in ("train/*", "val/*", "epoch"):
            self.run.define_metric(pattern, step_metric="step")
        id_file.write_text(json.dumps({"id": self.run.id, "project": self.run.project, "entity": self.run.entity,
                                       "url": self.run.url}, indent=1))

    @property
    def enabled(self) -> bool:
        return self.run is not None

    def log(self, rec: dict) -> None:
        """Log one log.jsonl record (train / val; other kinds are skipped)."""
        if self.run is not None and (metrics := metrics_from_log(rec)):
            self.run.log(metrics)

    def log_eval(self, result: dict, rows: list[dict] | None = None) -> None:
        """eval.py's scores into the run summary, and its answers as a table."""
        if self.run is None:
            return
        self.run.summary.update(flatten_eval(result))
        if rows:
            import wandb

            cols = ["id", "category", "question", "reference", "prediction", "exact"]
            norm = lambda t: " ".join(t.lower().split())
            # older eval files have no per-row category; it is then the eval's own (e.g. behavior)
            table = wandb.Table(columns=cols, data=[[r["id"], r.get("category", result["category"]),
                                                     r["question"], r["reference"],
                                                     r["prediction"], norm(r["reference"]) == norm(r["prediction"])]
                                                    for r in rows])
            self.run.log({f"eval/{result['category']}/answers": table})

    def finish(self, exit_code: int = 0) -> None:
        if self.run is not None:
            self.run.finish(exit_code=exit_code)
            self.run = None
