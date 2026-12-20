"""DriveLMScorer: DriveLM-style scores for free-text answers, following the official challenge code
(github.com/OpenDriveLab/DriveLM, challenge/extract_data.py and challenge/evaluation.py).

DriveLM does not score every question. Per keyframe it picks a few and gives each a tag that says
how it is scored:

    tag 0  accuracy   exact match: every behavior question, the first "moving status" perception
                      question, the first prediction question with a yes/no answer
    tag 1  GPT score  an LLM judge rates 0-100: up to three planning questions (actions, collision,
                      safe actions). Not computed here (it needs a paid API); we report the language
                      metrics on these questions instead, as a stand-in
    tag 2  language   BLEU-1..4, ROUGE-L, CIDEr: the first perception question whose answer names
                      every important object
    tag 3  match      F1 of the object coordinates in the answer against the reference (a predicted
                      point matches if |dx| + |dy| < 16 px): the first prediction question whose
                      answer lists every important object

Where we differ from the official script, on purpose or by necessity:
  * Accuracy questions stay free text. The challenge turns behavior and moving-status questions into
    4-way multiple choice; our model was trained on the free-text form, and exact match on it is
    stricter (a 4-way guess already gets 25%).
  * Tokenization for the language metrics is a regex (lower case, words, decimals, ids), not the
    Java PTB tokenizer, which needs a Java runtime. Scores are comparable between our runs, not
    exactly to the leaderboard.
  * The official script drops later questions whose coordinates the model's first answer did not
    find ("graph" filter). We score every tagged question, so all runs answer the same set.
  * The official match score averages F1 with a GPT score; we report F1 alone.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .metrics import ExactMatchScorer


class DriveLMScorer(ExactMatchScorer):
    """Selects the questions DriveLM's challenge scores and scores them its way."""

    TAG_NAMES = {0: "accuracy", 1: "gpt", 2: "language", 3: "match"}
    max_new_tokens = 256  # the object-list answers run to ~210 tokens
    MATCH_THRESHOLD_PX = 16.0

    def __init__(self, raw_qa: str | Path, val_jsonl: str | Path):
        super().__init__("drivelm")
        self.raw_qa, self.val_jsonl = Path(raw_qa), Path(val_jsonl)
        self.tags: dict[str, list[int]] = {}

    # ------------------------------------------------------------------ which questions
    def select(self, records: list[dict]) -> list[dict]:
        """The tagged records, grouped by kind so that long answers are generated in the same batches."""
        self.tags = self._cached_tags({r["keyframe"] for r in records})
        tagged = [r for r in records if r["id"] in self.tags]
        return sorted(tagged, key=lambda r: (min(self.tags[r["id"]]), r["category"], r["id"]))

    def row_extras(self, record: dict) -> dict:
        return {"tags": self.tags[record["id"]]}

    def _cached_tags(self, keyframes: set[str]) -> dict[str, list[int]]:
        """tag_questions(), saved as drivelm_tags.json next to val.jsonl. Parsing the raw QA file
        takes ~2 GB of RAM, too much beside a training run, and the tags never change for a split."""
        path = self.val_jsonl.with_name("drivelm_tags.json")
        if path.exists():
            saved = json.loads(path.read_text())
            if set(saved["keyframes"]) == keyframes:
                return saved["tags"]
        tags = self.tag_questions(self.raw_qa, keyframes)
        path.write_text(json.dumps({"source": str(self.raw_qa), "keyframes": sorted(keyframes), "tags": tags}))
        return tags

    @staticmethod
    def tag_questions(raw_qa: str | Path | dict, keyframes: set[str] | None = None) -> dict[str, list[int]]:
        """record id ("<keyframe>_<category>_<index>", as data/build_dataset.py writes it) -> tags,
        with the rules of DriveLM's challenge/extract_data.py. keyframes limits it to those keyframes."""
        data = raw_qa if isinstance(raw_qa, dict) else json.loads(Path(raw_qa).read_text())
        tags: dict[str, list[int]] = {}

        def add(kf, cat, i, tag):
            tags.setdefault(f"{kf}_{cat}_{i}", []).append(tag)

        for scene in data.values():
            for kf, frame in scene["key_frames"].items():
                if keyframes is not None and kf not in keyframes:
                    continue
                qa, infos = frame["QA"], frame.get("key_object_infos", {})
                classes = [o["Visual_description"].split(".")[0] for o in infos.values()]
                locations = list(infos)  # "<c1,CAM_FRONT,1088.3,497.5>"
                perception, prediction = qa.get("perception", []), qa.get("prediction", [])

                for i, q in enumerate(perception):  # names every important object
                    if all(c.lower() in q["A"].lower() for c in classes):
                        add(kf, "perception", i, 2)
                        break
                for i, q in enumerate(perception):
                    if "what is the moving status of object" in q["Q"].lower():
                        add(kf, "perception", i, 0)
                        break
                for i, q in enumerate(prediction):  # lists every important object
                    if all(loc.lower() in q["A"].lower() for loc in locations):
                        add(kf, "prediction", i, 3)
                        break
                for i, q in enumerate(prediction):
                    # the official rule, substring match included ("no" is also found in "not", "now")
                    if "yes" in q["A"].lower() or "no" in q["A"].lower():
                        add(kf, "prediction", i, 0)
                        break
                done = set()
                for i, q in enumerate(qa.get("planning", [])):
                    t = q["Q"].lower()
                    for key, hit in (("actions", "what actions could the ego vehicle take" in t),
                                     ("collision", "lead to a collision" in t),
                                     ("safe", "safe actions" in t)):
                        if hit and key not in done:
                            add(kf, "planning", i, 1)
                            done.add(key)
                    if len(done) == 3:
                        break
                for i, _ in enumerate(qa.get("behavior", [])):
                    add(kf, "behavior", i, 0)
        return tags

    # ------------------------------------------------------------------ scores
    def score(self, rows: list[dict]) -> dict:
        """Exact match over all rows, then the scores per tag."""
        by_tag = {t: [r for r in rows if t in r["tags"]] for t in self.TAG_NAMES}
        out: dict = {**super().score(rows), "questions_by_tag": {self.TAG_NAMES[t]: len(v) for t, v in by_tag.items()}}
        if by_tag[0]:
            acc = by_tag[0]
            out["accuracy"] = self.exact_match(acc)
            kinds = (("behavior", "behavior"), ("moving_status", "perception"), ("yes_no", "prediction"))
            out["accuracy_by_kind"] = {name: self.exact_match(sub) for name, cat in kinds
                                       if (sub := [r for r in acc if r["category"] == cat])}
        if by_tag[2]:
            out["language"] = self.language_scores([r["prediction"] for r in by_tag[2]],
                                                   [r["reference"] for r in by_tag[2]])
        if by_tag[3]:
            out["match_f1"] = 100 * sum(self.match_f1(r["prediction"], r["reference"]) for r in by_tag[3]) / len(by_tag[3])
        if by_tag[1]:  # stand-in for the GPT score
            out["planning_language"] = self.language_scores([r["prediction"] for r in by_tag[1]],
                                                            [r["reference"] for r in by_tag[1]])
        return out

    @classmethod
    def match_f1(cls, answer: str, reference: str) -> float:
        """F1 of the (x, y) points in answer against those in reference, as challenge/evaluation.py
        match_result: each predicted point takes the nearest unmatched reference point (L1 distance)
        and counts as a hit when that distance is under MATCH_THRESHOLD_PX."""
        def points(s):
            nums = [float(x) for x in re.findall(r"\d+\.\d+", s)]
            nums = nums[: len(nums) // 2 * 2]  # an unpaired last number is dropped
            return [(nums[k], nums[k + 1]) for k in range(0, len(nums), 2)]

        pred, gt = points(answer), points(reference)
        n_gt, tp, fp = len(gt), 0, 0
        for px, py in pred:
            if gt:
                j = min(range(len(gt)), key=lambda k: abs(px - gt[k][0]) + abs(py - gt[k][1]))
                if abs(px - gt[j][0]) + abs(py - gt[j][1]) < cls.MATCH_THRESHOLD_PX:
                    tp += 1
                    gt.pop(j)
                    continue
            fp += 1
        fn = n_gt - tp
        precision, recall = tp / (tp + fp + 1e-8), tp / (tp + fn + 1e-8)
        return 2 * precision * recall / (precision + recall + 1e-8)

    @staticmethod
    def tokenize(text: str) -> str:
        """Lower case; keep decimals, words and ids (CAM_FRONT, c1); drop punctuation."""
        return " ".join(re.findall(r"\d+\.\d+|[a-z0-9_]+", text.lower()))

    @classmethod
    def language_scores(cls, predictions: list[str], references: list[str]) -> dict[str, float]:
        """BLEU-1..4, ROUGE-L and CIDEr (pycocoevalcap), one reference per question, as the official
        CocoEvaluator. CIDEr weighs n-grams by how rare they are among these references, so it
        depends on the question set: compare runs only on the same set."""
        from pycocoevalcap.bleu.bleu import Bleu
        from pycocoevalcap.cider.cider import Cider
        from pycocoevalcap.rouge.rouge import Rouge

        res = {i: [cls.tokenize(p) or "empty"] for i, p in enumerate(predictions)}
        gts = {i: [cls.tokenize(r)] for i, r in enumerate(references)}
        bleu, _ = Bleu(4).compute_score(gts, res, verbose=0)
        out = {f"BLEU-{n + 1}": bleu[n] for n in range(4)}
        out["ROUGE-L"], _ = Rouge().compute_score(gts, res)
        out["CIDEr"], _ = Cider().compute_score(gts, res)
        return {k: float(v) for k, v in out.items()}
