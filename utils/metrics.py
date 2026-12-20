"""Scorers for generated answers. Each one picks the questions it scores (select) and scores the
answers (score); eval.py's Evaluator uses them all the same way.

    ExactMatchScorer("planning")   exact match on one question category
    BehaviorScorer()               + steering and speed accuracy of the behavior answers
    DriveLMScorer(...)             DriveLM-style scores (utils/drivelm_metrics.py)

A row is a dict with at least "reference" and "prediction", as eval.py writes them.
"""
from __future__ import annotations

import re


class ExactMatchScorer:
    """Scores one question category by exact match (after lower-casing and squeezing spaces).
    For free-text answers this is a lower bound. The other scorers build on this one."""

    max_new_tokens = 96  # generation budget: enough for the category's longest answers

    def __init__(self, category: str):
        self.category = category

    def select(self, records: list[dict]) -> list[dict]:
        """The val records this scorer scores."""
        return [r for r in records if r["category"] == self.category]

    def row_extras(self, record: dict) -> dict:
        """Extra fields to store with each answer (see DriveLMScorer)."""
        return {}

    def score(self, rows: list[dict]) -> dict:
        return {"exact_match": self.exact_match(rows)}

    @staticmethod
    def normalize(text: str) -> str:
        return " ".join(text.lower().split())

    @classmethod
    def exact_match(cls, rows: list[dict]) -> float:
        return sum(cls.normalize(r["reference"]) == cls.normalize(r["prediction"]) for r in rows) / max(len(rows), 1)


class BehaviorScorer(ExactMatchScorer):
    """Behavior answers have a fixed form, "The ego vehicle is <steering>. The ego vehicle is
    <speed>.", with 5 steering and 5 speed classes. Scored as a whole and per part."""

    STEER = ["steering to the left", "slightly steering to the left", "going straight",
             "slightly steering to the right", "steering to the right"]
    SPEED = ["not moving", "driving slowly", "driving with normal speed", "driving fast", "driving very fast"]
    _SPEED_RE = re.compile(r"(not moving|driving very fast|driving fast|driving slowly|driving with normal speed)")

    def __init__(self):
        super().__init__("behavior")

    @classmethod
    def parse(cls, text: str) -> tuple[str | None, str | None]:
        """(steering class, speed class) of a behavior answer, None where it does not parse."""
        t = text.lower()
        steer = next((s for s in sorted(cls.STEER, key=len, reverse=True) if s in t), None)  # longest first
        m = cls._SPEED_RE.search(t)
        return steer, (m.group(1) if m else None)

    def score(self, rows: list[dict]) -> dict:
        """Exact match, steering and speed accuracy, unparsed predictions, and the share whose
        speed class is right or one class off (classes are ordered from not moving to very fast)."""
        parts = [(self.parse(r["reference"]), self.parse(r["prediction"])) for r in rows]
        n = max(len(rows), 1)
        off = [abs(self.SPEED.index(ref[1]) - self.SPEED.index(pred[1])) for ref, pred in parts if ref[1] and pred[1]]
        return {**super().score(rows),
                "steering_accuracy": sum(ref[0] == pred[0] for ref, pred in parts) / n,
                "speed_accuracy": sum(ref[1] == pred[1] for ref, pred in parts) / n,
                "unparsed": sum(None in pred for _, pred in parts),
                "speed_within_one_class": sum(o <= 1 for o in off) / n}
