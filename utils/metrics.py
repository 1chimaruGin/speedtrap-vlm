"""Scorers for generated answers. Each one picks the questions it scores (select) and scores the
answers (score); eval.py's Evaluator uses them all the same way.

    ExactMatchScorer("planning")   exact match on one question category
    BehaviorScorer()               + steering and speed accuracy of the behavior answers
    DriveLMScorer(...)             DriveLM-style scores (utils/drivelm_metrics.py)
    Comma2k19Scorer()              the comma2k19 questions, per question kind and answer part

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


class Comma2k19Scorer(ExactMatchScorer):
    """The comma2k19 questions (data/build_comma2k19.py), each kind scored by the parts of its
    fixed answer form. "now" questions describe the moment of the image; "next" ones the 3 s after.

        behavior_now  "The ego vehicle is <steering>. The ego vehicle is <speed>."  (BehaviorScorer)
        lead_now      "Yes, about <N> meters ahead." / "No."   yes/no accuracy, distance error
        action_next   "The ego vehicle will <speed change> and <turn>."   per-part accuracy
        gap_next      "It will get smaller." / "... stay about the same." / "... get larger."

    The answer classes are unbalanced (about 3 in 4 action_next answers say "keep its speed"), so
    each part also reports its majority baseline (always answering the most common reference
    class) and its macro recall (the mean of the per-class recalls; the majority baseline scores
    1 / number of classes on it).

    keyframes: score the questions of this many keyframes, spread evenly over val (val is ordered
    by drive, so the first N would cover only a few drives); 0 = every question.
    """

    max_new_tokens = 48  # the longest answer is about 20 tokens
    KINDS = {"What is the ego vehicle doing now?": "behavior_now",
             "Is there a vehicle ahead of the ego vehicle in its lane?": "lead_now",
             "What will the ego vehicle do in the next 3 seconds?": "action_next",
             "How will the distance to the vehicle ahead change in the next 3 seconds?": "gap_next"}
    SPEED_CHANGE = ["stay stopped", "come to a stop", "start moving", "slow down", "speed up", "keep its speed"]
    TURN = ["go straight", "turn slightly left", "turn slightly right", "turn left", "turn right"]
    GAP = ["get smaller", "stay about the same", "get larger"]
    _DISTANCE_RE = re.compile(r"about (\d+(?:\.\d+)?) meters")

    def __init__(self, keyframes: int = 1000):
        super().__init__("comma2k19")
        self.keyframes = keyframes

    def select(self, records: list[dict]) -> list[dict]:
        records = [r for r in records if r["texts"][0]["user"] in self.KINDS]
        order = list(dict.fromkeys(r["keyframe"] for r in records))
        if self.keyframes and len(order) > self.keyframes:
            keep = {order[i * len(order) // self.keyframes] for i in range(self.keyframes)}
            records = [r for r in records if r["keyframe"] in keep]
        return records

    def row_extras(self, record: dict) -> dict:
        return {"kind": self.KINDS[record["texts"][0]["user"]], "when": record.get("when"), "car": record.get("car")}

    # ------------------------------------------------------------------ parsing
    @staticmethod
    def _find(text: str, classes: list[str]) -> str | None:
        """The longest class name found in the text (so "turn slightly left" wins over "turn left")."""
        t = text.lower()
        return next((c for c in sorted(classes, key=len, reverse=True) if c in t), None)

    @classmethod
    def parse_action(cls, text: str) -> tuple[str | None, str | None]:
        """(speed change, turn) of an action_next answer."""
        return cls._find(text, cls.SPEED_CHANGE), cls._find(text, cls.TURN)

    @classmethod
    def parse_lead(cls, text: str) -> tuple[bool | None, float | None]:
        """(is there a vehicle ahead, its distance in meters) of a lead_now answer."""
        t = text.strip().lower()
        if t.startswith("yes"):
            m = cls._DISTANCE_RE.search(t)
            return True, (float(m.group(1)) if m else None)
        return (False, None) if t.startswith("no") else (None, None)

    @classmethod
    def parse_gap(cls, text: str) -> str | None:
        return cls._find(text, cls.GAP)

    # ------------------------------------------------------------------ scores
    @staticmethod
    def class_scores(pairs: list[tuple], name: str) -> dict:
        """Accuracy, majority baseline and macro recall of (reference, prediction) class pairs."""
        if not pairs:
            return {}
        refs = [ref for ref, _ in pairs]
        classes = sorted(set(refs), key=refs.count, reverse=True)
        recall = [sum(p == c for r, p in pairs if r == c) / refs.count(c) for c in classes]
        return {f"{name}_accuracy": sum(r == p for r, p in pairs) / len(pairs),
                f"{name}_majority_baseline": refs.count(classes[0]) / len(pairs),
                f"{name}_macro_recall": sum(recall) / len(recall)}

    def score(self, rows: list[dict]) -> dict:
        for r in rows:
            r.setdefault("kind", self.KINDS.get(r["question"]))
        by_kind = {k: [r for r in rows if r["kind"] == k] for k in self.KINDS.values()}
        out = {**super().score(rows), "questions_by_kind": {k: len(v) for k, v in by_kind.items()}}
        for when in ("now", "next"):
            out[f"{when}_exact_match"] = self.exact_match([r for r in rows if (r["kind"] or "").endswith(when)])

        behavior = BehaviorScorer().score(by_kind["behavior_now"]) if by_kind["behavior_now"] else {}
        out.update({f"behavior_now_{k}": v for k, v in behavior.items() if k != "speed_within_one_class"})

        lead = [(self.parse_lead(r["reference"]), self.parse_lead(r["prediction"])) for r in by_kind["lead_now"]]
        out.update(self.class_scores([(ref[0], pred[0]) for ref, pred in lead], "lead_now"))
        errors = [abs(ref[1] - pred[1]) for ref, pred in lead if ref[1] is not None and pred[1] is not None]
        if errors:
            out["lead_now_distance_mae_m"] = sum(errors) / len(errors)
            out["lead_now_distance_within_10m"] = sum(e <= 10 for e in errors) / len(errors)

        action = [(self.parse_action(r["reference"]), self.parse_action(r["prediction"])) for r in by_kind["action_next"]]
        out["action_next_exact_match"] = self.exact_match(by_kind["action_next"])
        out.update(self.class_scores([(ref[0], pred[0]) for ref, pred in action], "action_next_speed"))
        out.update(self.class_scores([(ref[1], pred[1]) for ref, pred in action], "action_next_turn"))

        gap = [(self.parse_gap(r["reference"]), self.parse_gap(r["prediction"])) for r in by_kind["gap_next"]]
        out.update(self.class_scores(gap, "gap_next"))
        return out
