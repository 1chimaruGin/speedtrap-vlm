"""PyTorch dataset for the DriveLM-nuScenes JSONL written by data/build_dataset.py.

One JSONL record = one question on one keyframe. For a Qwen3.5 vision-language model the dataset
turns it into

    <|im_start|>user
    CAM_FRONT: <|vision_start|><|image_pad|>…<|vision_end|>
    …(one line per camera)…
    Vehicle state: <|can_pad|>            (can_mode="tensor")  or a sentence (can_mode="text")
    <question><|im_end|>
    <|im_start|>assistant
    <think>

    </think>

    <answer><|im_end|>

with labels = -100 everywhere except the answer and its <|im_end|>, so the loss is on the answer
only. The prompt part is exactly what the model sees at generation time with thinking off.

Experiments (see EXPERIMENTS) differ only in what goes into the prompt:
    image_only    images, no CAN
    image_can     images + CAN through a separate encoder: a normalized CAN vector is returned as
                  `can_values`, and `<|can_pad|>` placeholder tokens mark where its embedding goes
    can_text      images + CAN written into the prompt as a sentence
    can_only      CAN through the encoder, no images
    can_swapped   like image_can, but each keyframe gets another keyframe's CAN (fixed seed)
    *_hist        the same with the last 3 s of speed and acceleration added to the CAN input
                  (record["can"]["history"]; see data/build_dataset.py --history)
"""
from __future__ import annotations

import collections
import json
import math
import os
import random
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import Dataset

from .can import CAN_FIELDS, HISTORY_FIELDS, can_sentence, n_can_inputs, swap_map

CAN_TOKEN = "<|can_pad|>"
IGNORE_INDEX = -100
PATCH = 32  # Qwen3.5 vision: 16 px patches merged 2x2 -> one token per 32x32 px
# A later question in a packed sample. Every answer, not only the first, follows the empty think
# block, because that is what precedes an answer at inference time (thinking off). The chat
# template would drop the block from earlier turns; we keep it on purpose.
FOLLOW_UP = "\n<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


@dataclass(frozen=True)
class Experiment:
    use_images: bool = True
    can_mode: str = "none"  # "none" | "tensor" | "text"
    swap_can: bool = False
    can_history: bool = False  # add the past few seconds of speed and acceleration

    def __post_init__(self):
        if self.can_mode not in ("none", "tensor", "text"):
            raise ValueError(f"can_mode must be none, tensor or text, not {self.can_mode!r}")
        if not self.use_images and self.can_mode == "none":
            raise ValueError("an experiment needs images, CAN, or both")
        if self.can_history and self.can_mode == "none":
            raise ValueError("can_history needs CAN")


EXPERIMENTS = {
    "image_only": Experiment(use_images=True, can_mode="none"),
    "image_can": Experiment(use_images=True, can_mode="tensor"),
    "can_text": Experiment(use_images=True, can_mode="text"),
    "can_only": Experiment(use_images=False, can_mode="tensor"),
    "can_swapped": Experiment(use_images=True, can_mode="tensor", swap_can=True),
    "image_can_hist": Experiment(use_images=True, can_mode="tensor", can_history=True),
    "can_text_hist": Experiment(use_images=True, can_mode="text", can_history=True),
    "can_only_hist": Experiment(use_images=False, can_mode="tensor", can_history=True),
}


CAMERA_PRESETS = {"all": None, "front": ["CAM_FRONT"]}  # None = every camera the record holds


def camera_list(spec: str) -> list[str] | None:
    """"all", "front", or a comma-separated list such as "CAM_FRONT,CAM_BACK"."""
    return CAMERA_PRESETS[spec] if spec in CAMERA_PRESETS else spec.split(",")


def parse_image_size(text: str) -> tuple[int, int]:
    """"384x224" -> (384, 224), width first."""
    w, h = (int(x) for x in text.lower().split("x"))
    return w, h


# ---------------------------------------------------------------------------- processor
def load_processor(model_id: str = "Qwen/Qwen3.5-2B", image_size: tuple[int, int] = (384, 224)):
    """Qwen processor that keeps images at exactly image_size (W, H) and knows <|can_pad|>.

    Returns (processor, can_token_id). The CAN token reuses a spare row of the embedding matrix
    when there is one, so the model does not need resize_token_embeddings.
    """
    from transformers import AutoProcessor

    w, h = image_size
    if w % PATCH or h % PATCH:
        raise ValueError(f"image_size {image_size} must be multiples of {PATCH}")
    proc = AutoProcessor.from_pretrained(model_id)
    ip = proc.image_processor
    ip.size = {"shortest_edge": w * h, "longest_edge": w * h}  # min = max = w*h: no further resizing
    for attr in ("min_pixels", "max_pixels"):
        if hasattr(ip, attr):
            setattr(ip, attr, w * h)
    tok = proc.tokenizer
    if CAN_TOKEN not in tok.get_vocab():
        tok.add_tokens([CAN_TOKEN], special_tokens=True)  # Qwen3.5-2B: id 248077 < embedding rows 248320
    return proc, tok.convert_tokens_to_ids(CAN_TOKEN)


# ---------------------------------------------------------------------------- prompt pieces
# Module-level so that inference on raw inputs (inference.Predictor, app.py) builds exactly the
# prompt and CAN vector that training saw, without a JSONL file.
def can_vector(can: dict | None, can_stats: dict, history_steps: int = 0) -> tuple[torch.Tensor, bool]:
    """Normalized CAN vector and whether CAN was present. With history, each step adds speed,
    accel and a valid flag; a step with no record (e.g. before the log starts) is (0, 0, 0), the
    mean with valid = 0."""
    if not can:
        return torch.zeros(n_can_inputs(history_steps)), False
    m, s = can_stats["mean"], can_stats["std"]
    vals = [0.0 if can.get(k) is None else (float(can[k]) - m[k]) / s[k] for k in CAN_FIELDS]
    if history_steps:
        h = can["history"]
        for i in range(history_steps):
            ok = all(h[k][i] is not None for k in HISTORY_FIELDS)
            vals += [(float(h[k][i]) - m[k]) / s[k] if ok else 0.0 for k in HISTORY_FIELDS] + [float(ok)]
    return torch.tensor(vals, dtype=torch.float32), True


def prompt_content(question: str, cams: list[str], experiment: Experiment, n_can_tokens: int = 1,
                   can: dict | None = None) -> list[dict]:
    """The user turn as chat-template content: one line per camera, then the vehicle state
    (placeholders for the CAN encoder, or a sentence), then the question."""
    content = []
    for cam in cams:
        content += [{"type": "text", "text": f"{cam}: "}, {"type": "image"}, {"type": "text", "text": "\n"}]
    if experiment.can_mode == "tensor":
        content.append({"type": "text", "text": "Vehicle state: " + CAN_TOKEN * n_can_tokens + "\n"})
    elif experiment.can_mode == "text":
        content.append({"type": "text", "text": can_sentence(can, history=experiment.can_history) + "\n"})
    content.append({"type": "text", "text": question})
    return content


# ---------------------------------------------------------------------------- dataset
class DriveLMDataset(Dataset):
    """Reads a JSONL split lazily (byte offsets), so memory stays small with many workers.

    Args:
        jsonl: train.jsonl / val.jsonl from build_dataset.py
        image_root: folder the record image paths are relative to (manifest.json "image_root")
        processor: from load_processor(); its image size must match image_size
        experiment: an Experiment or a key of EXPERIMENTS
        can_stats: compute_can_stats(train.jsonl); required for can_mode="tensor"
        image_size: (W, H), multiples of 32; tokens per image = (W/32) * (H/32)
        cameras: subset/order of cameras to use; None = whatever the record holds
        n_can_tokens: how many <|can_pad|> placeholders the CAN encoder fills
        max_length: answers are cut so the sequence fits; prompts are never cut
        image_cache: optional folder of pre-resized images with the same relative paths
        swap_seed: seed for can_swapped
        pack: 1 = one question per item. N > 1 = each item is one keyframe with up to N of its
            questions as a multi-turn conversation: the images (and CAN) appear once, every answer
            is labelled. Images are then encoded once per N questions instead of once per question.
            Call set_epoch() before each epoch to regroup the questions in a new random order.
        pack_seed: seed for the grouping
        questions_per_keyframe: 0 = every question. N > 0 = use at most N questions of each
            keyframe per epoch, spread as evenly as the keyframe allows over its categories, and
            new ones each epoch until a category runs out (see sample_questions). Every keyframe
            is kept. The choice depends only on sample_seed, the epoch and the keyframe, so it is
            the same for every experiment and training seed.
        sample_seed: seed for questions_per_keyframe
    """

    def __init__(self, jsonl, image_root, processor, experiment="image_only", can_stats=None,
                 image_size=(384, 224), cameras=None, n_can_tokens=1, max_length=4096,
                 image_cache=None, swap_seed=0, can_token_id=None, pack=1, pack_seed=0,
                 questions_per_keyframe=0, sample_seed=0):
        self.jsonl = str(jsonl)
        self.image_root = Path(image_root)
        self.image_cache = Path(image_cache) if image_cache else None
        self.proc = processor
        self.tok = processor.tokenizer
        self.exp = EXPERIMENTS[experiment] if isinstance(experiment, str) else experiment
        self.image_size = tuple(image_size)
        self.cameras = list(cameras) if cameras else None
        self.n_can_tokens = n_can_tokens
        self.max_length = max_length
        self.can_token_id = can_token_id if can_token_id is not None else self.tok.convert_tokens_to_ids(CAN_TOKEN)
        if self.exp.can_mode == "tensor" and can_stats is None:
            raise ValueError("can_mode='tensor' needs can_stats from the training split")
        self.can_stats = can_stats
        self._end_ids = self.tok("<|im_end|>", add_special_tokens=False)["input_ids"]
        self.pack, self.pack_seed = pack, pack_seed

        # one pass: line offsets, each keyframe's lines by category, and its CAN (for swapping)
        self.offsets = array("q")
        self.can_by_kf, scene_of, by_kf_cat = {}, {}, {}
        with open(self.jsonl, "rb") as f:
            pos = 0
            for n, line in enumerate(f):
                self.offsets.append(pos)
                pos += len(line)
                r = json.loads(line)
                if r["keyframe"] not in self.can_by_kf:
                    self.can_by_kf[r["keyframe"]] = r.get("can")
                    scene_of[r["keyframe"]] = r["scene"]
                by_kf_cat.setdefault(r["keyframe"], {}).setdefault(r["category"], []).append(n)

        self.by_kf_cat = by_kf_cat
        self.questions_per_keyframe, self.sample_seed = questions_per_keyframe, sample_seed
        self.category_counts_all = collections.Counter()
        for by_cat in by_kf_cat.values():
            for c, ls in by_cat.items():
                self.category_counts_all[c] += len(ls)
        self.donor = swap_map(list(self.can_by_kf), scene_of, swap_seed) if self.exp.swap_can else None
        self.history_steps = 0
        if self.exp.can_history:
            steps = {len(c["history"]["dt"]) for c in self.can_by_kf.values() if c and c.get("history")}
            if len(steps) != 1:
                raise ValueError(f"{self.jsonl}: can_history needs every keyframe to have the same CAN history "
                                 f"(found lengths {sorted(steps)}); rebuild with data/build_dataset.py --history")
            self.history_steps = steps.pop()
        self._fh, self._pid = None, None
        self.groups = None
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        """Choose this epoch's questions (questions_per_keyframe), then, when packing, split each
        keyframe's questions into groups of at most `pack` in an order fixed by (pack_seed, epoch,
        keyframe). len(self) is the same in every epoch; only the content changes."""
        self.lines_by_kf = {}
        self.category_counts = collections.Counter()
        for kf, by_cat in self.by_kf_cat.items():
            if self.questions_per_keyframe > 0:
                by_cat = sample_questions(by_cat, self.questions_per_keyframe, epoch, f"{self.sample_seed}-{kf}")
            self.lines_by_kf[kf] = sorted(n for ls in by_cat.values() for n in ls)
            for c, ls in by_cat.items():
                self.category_counts[c] += len(ls)
        self.lines = array("q", sorted(n for ls in self.lines_by_kf.values() for n in ls))  # item i -> JSONL line
        if self.pack <= 1:
            return
        groups = []
        for kf, lines in self.lines_by_kf.items():
            lines = lines[:]
            random.Random(f"{self.pack_seed}-{epoch}-{kf}").shuffle(lines)
            n = math.ceil(len(lines) / self.pack)
            groups += [lines[j::n] for j in range(n)]  # n groups of nearly equal size
        self.groups = groups

    def __len__(self):
        return len(self.groups) if self.groups is not None else len(self.lines)

    @property
    def n_questions(self) -> int:
        """Questions used per epoch (after questions_per_keyframe), packed or not."""
        return len(self.lines)

    # -- pieces
    def record(self, i: int) -> dict:
        """Line i of the JSONL file (a line number, not an item index: see self.lines)."""
        if self._fh is None or self._pid != os.getpid():  # reopen in each DataLoader worker
            self._fh, self._pid = open(self.jsonl, "rb"), os.getpid()
        self._fh.seek(self.offsets[i])
        return json.loads(self._fh.readline())

    def _can_for(self, r: dict) -> dict | None:
        return self.can_by_kf[self.donor[r["keyframe"]]] if self.donor else r.get("can")

    @property
    def n_can_inputs(self) -> int:
        """Length of can_values: the CanEncoder's n_inputs."""
        return n_can_inputs(self.history_steps)

    def can_tensor(self, can: dict | None) -> tuple[torch.Tensor, bool]:
        """Normalized CAN vector and whether CAN was present (see can_vector)."""
        return can_vector(can, self.can_stats, self.history_steps)

    def _images(self, r: dict) -> tuple[list[str], list[Image.Image]]:
        paths = r["images"]
        if self.cameras:
            by_cam = {p.split("/")[0]: p for p in paths}
            paths = [by_cam[c] for c in self.cameras]
        out = []
        for p in paths:
            src = self.image_cache / p if self.image_cache and (self.image_cache / p).exists() else self.image_root / p
            im = Image.open(src).convert("RGB")
            if im.size != self.image_size:
                im = im.resize(self.image_size, Image.BICUBIC)
            out.append(im)
        return [p.split("/")[0] for p in paths], out

    def prompt_content(self, r: dict, cams: list[str]) -> list[dict]:
        return prompt_content(r["texts"][0]["user"], cams, self.exp, self.n_can_tokens, self._can_for(r))

    def prompt_text(self, r: dict, cams: list[str]) -> str:
        msgs = [{"role": "user", "content": self.prompt_content(r, cams)}]
        return self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    # -- item
    def __getitem__(self, i: int) -> dict[str, Any]:
        if self.groups is not None:
            return self.build([self.record(j) for j in self.groups[i]])
        return self.build([self.record(self.lines[i])])

    def build(self, recs: list[dict]) -> dict[str, Any]:
        """Token ids and labels for one keyframe and one or more of its questions (recs[0] first)."""
        r = recs[0]
        if self.exp.use_images:
            cams, images = self._images(r)
        else:
            cams, images = [], None
        prompt = self.prompt_text(r, cams)
        enc = self.proc(text=[prompt], images=images, return_tensors="pt")
        prompt_ids = enc["input_ids"][0]
        ids, labels = [prompt_ids], [torch.full_like(prompt_ids, IGNORE_INDEX)]
        length, truncated, n_questions = len(prompt_ids), False, 0
        for k, rec in enumerate(recs):
            if k == 0:
                question_ids = torch.zeros(0, dtype=torch.long)  # the first question is in the prompt
            else:
                question_ids = torch.tensor(self.tok(FOLLOW_UP.format(question=rec["texts"][0]["user"]),
                                                     add_special_tokens=False)["input_ids"])
            answer_ids = torch.tensor(self.tok(rec["texts"][0]["assistant"], add_special_tokens=False)["input_ids"]
                                      + self._end_ids)
            room = self.max_length - length - len(question_ids)
            if k == 0:
                if room < len(self._end_ids) + 1:
                    raise ValueError(f"prompt of record {r['id']} is {len(prompt_ids)} tokens, over max_length {self.max_length}")
                if len(answer_ids) > room:  # cut the answer, keep its <|im_end|>
                    truncated = True
                    answer_ids = torch.cat([answer_ids[: room - len(self._end_ids)], answer_ids[-len(self._end_ids):]])
            elif len(answer_ids) > room:  # later questions that do not fit are left out
                truncated = True
                break
            ids += [question_ids, answer_ids]
            labels += [torch.full_like(question_ids, IGNORE_INDEX), answer_ids]
            length += len(question_ids) + len(answer_ids)
            n_questions += 1
        input_ids = torch.cat(ids)
        packed = len(recs) > 1
        item = {
            "input_ids": input_ids,
            "labels": torch.cat(labels),
            "id": r["id"] + (f"+{n_questions - 1}" if packed else ""),
            "category": "packed" if packed else r["category"],
            "truncated": truncated,
            "n_questions": n_questions,
        }
        # per-token extras the processor may add (e.g. mm_token_type_ids) are extended over the answers
        for k, v in enc.items():
            if k in ("input_ids", "attention_mask"):
                continue
            if torch.is_tensor(v) and v.dim() == 2 and v.shape == enc["input_ids"].shape:
                item[k] = torch.cat([v[0], torch.zeros(len(input_ids) - len(prompt_ids), dtype=v.dtype)])
            else:
                item[k] = v
        if self.exp.can_mode == "tensor":
            item["can_values"], item["can_present"] = self.can_tensor(self._can_for(r))
        return item


# ---------------------------------------------------------------------------- question sampling
def sample_questions(by_cat: dict[str, list[int]], cap: int, epoch: int, key: str) -> dict[str, list[int]]:
    """At most `cap` of one keyframe's questions for one epoch, spread as evenly as possible over
    its categories, and different questions in each epoch until a category runs out.

    How many per category (the quota): round robin over the categories, skipping categories that
    have no questions left. With cap 16 and 4 categories that is 4 of each; a keyframe with only 1
    behavior question gets 1 behavior and 5 of each other category. The category that starts the
    round robin is random, so no category is always the one that gets the extra question.

    Which ones: each category's questions are shuffled once (fixed by `key`, the seed and the
    keyframe), and epoch e takes the next `quota` of them, wrapping around at the end. A category
    with 40 questions and quota 5 so uses 40 different questions over 8 epochs before repeating.
    """
    rng = random.Random(key)
    order = {c: rng.sample(ls, len(ls)) for c, ls in sorted(by_cat.items())}
    cats = sorted(order)
    rng.shuffle(cats)
    quota, left = dict.fromkeys(cats, 0), cap
    while left > 0 and any(quota[c] < len(order[c]) for c in cats):
        for c in cats:
            if quota[c] < len(order[c]) and left > 0:
                quota[c] += 1
                left -= 1
    return {c: sorted(order[c][(epoch * quota[c] + j) % len(order[c])] for j in range(quota[c]))
            for c in cats if quota[c]}


# ---------------------------------------------------------------------------- length estimate
def sequence_length(ds: DriveLMDataset, i: int) -> dict:
    """Token counts of item i (one question, unpacked) without loading images: each <|image_pad|> expands to
    (W/32)*(H/32) tokens at a fixed image size."""
    r = ds.record(ds.lines[i])
    cams = ([c for c in ds.cameras] if ds.cameras else [p.split("/")[0] for p in r["images"]]) if ds.exp.use_images else []
    prompt = ds.prompt_text(r, cams)
    per_image = (ds.image_size[0] // PATCH) * (ds.image_size[1] // PATCH)
    text_ids = ds.tok(prompt, add_special_tokens=False)["input_ids"]
    n_prompt = len(text_ids) + len(cams) * (per_image - 1)
    n_answer = len(ds.tok(r["texts"][0]["assistant"], add_special_tokens=False)["input_ids"]) + len(ds._end_ids)
    return {"prompt": n_prompt, "answer": n_answer, "total": n_prompt + n_answer, "image_tokens": len(cams) * per_image}
