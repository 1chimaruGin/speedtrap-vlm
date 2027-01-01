"""W&B tracking: how log.jsonl records and eval scores become W&B metrics, and the run-id file.
W&B runs in disabled mode here: nothing is sent."""
import json

import pytest

from utils.tracking import ID_FILE, Tracker, flatten_eval, metrics_from_log


def test_train_record():
    rec = {"kind": "train", "time": 1.0, "step": 10, "epoch": 0.01, "loss": 0.9, "lr": 2e-5, "peak_gib": 7.2}
    assert metrics_from_log(rec) == {"step": 10, "epoch": 0.01, "train/loss": 0.9, "train/lr": 2e-5,
                                     "train/peak_gib": 7.2}


def test_val_record():
    rec = {"kind": "val", "time": 1.0, "step": 449, "val_loss": 0.35, "val_loss_behavior": 0.02,
           "val_tokens": 5636, "seconds": 51.5}
    assert metrics_from_log(rec) == {"step": 449, "val/loss": 0.35, "val/loss_behavior": 0.02,
                                     "val/tokens": 5636, "val/seconds": 51.5}


def test_other_records_are_skipped():
    assert metrics_from_log({"kind": "paused", "step": 5, "epoch": 0}) == {}


def test_flatten_eval():
    result = {"run": "storage/runs/x", "experiment": "image_can", "checkpoint": "step_8980", "category": "drivelm",
              "questions": 2807, "accuracy": 0.89, "language": {"BLEU-4": 0.58, "CIDEr": 0.24},
              "questions_by_tag": {"match": 121}}
    assert flatten_eval(result) == {"eval/drivelm/questions": 2807, "eval/drivelm/accuracy": 0.89,
                                    "eval/drivelm/language/BLEU-4": 0.58, "eval/drivelm/language/CIDEr": 0.24,
                                    "eval/drivelm/questions_by_tag/match": 121}


def test_disabled_tracker_does_nothing(tmp_path):
    t = Tracker(tmp_path, enabled=False)
    t.log({"kind": "train", "step": 1, "loss": 1.0})
    t.log_eval({"category": "behavior", "exact_match": 0.5})
    t.finish()
    assert not t.enabled and not (tmp_path / ID_FILE).exists()


def test_tracker_remembers_its_run(tmp_path, monkeypatch):
    pytest.importorskip("wandb")
    monkeypatch.setenv("WANDB_MODE", "disabled")
    t = Tracker(tmp_path, enabled=True, config={"lr": 2e-4})
    t.log({"kind": "train", "step": 1, "epoch": 0.0, "loss": 1.0})
    t.log_eval({"category": "behavior", "exact_match": 0.5},
               [{"id": "a", "category": "behavior", "question": "q", "reference": "Yes.", "prediction": "yes."},
                {"id": "b", "question": "q", "reference": "No.", "prediction": "No."}])  # older files: no category
    saved = json.loads((tmp_path / ID_FILE).read_text())
    t.finish()
    assert saved["id"] and saved["project"]
