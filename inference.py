#!/usr/bin/env python3
"""Answer questions about nuScenes keyframes (6 camera images + CAN bus) with a trained run.

    python inference.py --run storage/runs/image_can_5ep --keyframe dae47bb946e8418eb0fea1267c1ba730
    python inference.py --run storage/runs/image_can_5ep --keyframe dae47bb9... --question "What are the important objects in the current scene?"

The keyframe is looked up in the run's val.jsonl (held-out scenes); without --question it asks the
keyframe's behavior question and prints the reference answer next to the model's. The run folder
gives everything else: experiment, image size, cameras, CAN normalization (config.json) and the
newest checkpoint (or --checkpoint).

As a library:

    runner = Runner("storage/runs/image_can_5ep")
    answers = runner.answer(records)                 # records: dicts from val.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from data import EXPERIMENTS, DriveLMDataset, camera_list, load_processor, parse_image_size
from models import SpeedtrapVLM


class Runner:
    """A trained run, loaded from its folder, ready to answer questions on val records."""

    def __init__(self, run_dir, checkpoint=None, data=None, device="cuda"):
        run_dir = Path(run_dir)
        cfg = json.loads((run_dir / "config.json").read_text())
        a = cfg["args"]
        self.experiment = a["experiment"]
        self.exp = EXPERIMENTS[self.experiment]
        self.checkpoint = Path(checkpoint) if checkpoint else sorted(run_dir.glob("step_*[0-9]"))[-1]
        size = parse_image_size(a["image_size"])
        data = Path(data or a["data"])
        manifest = json.loads((data / "manifest.json").read_text())

        self.processor, self.can_token_id = load_processor(a["model"], size)
        self.tok = self.processor.tokenizer
        # the dataset builds prompts exactly as in training (and the can_swapped donor map)
        self.ds = DriveLMDataset(data / "val.jsonl", manifest["image_root"], self.processor, experiment=self.exp,
                                 can_stats=cfg["can_stats"], image_size=size, cameras=camera_list(a["cameras"]),
                                 image_cache=a.get("image_cache") if a.get("image_cache") not in (None, "None") else None,
                                 can_token_id=self.can_token_id, swap_seed=a["seed"],
                                 n_can_tokens=a.get("can_tokens", 1))
        self.uses_can_encoder = self.exp.can_mode == "tensor"
        self.vlm = SpeedtrapVLM.build(a["model"], lora_r=a["lora_r"], train_projector=not a["no_train_projector"],
                                      can_inputs=self.ds.n_can_inputs if self.uses_can_encoder else 0,
                                      can_tokens=a.get("can_tokens", 1), can_token_id=self.can_token_id,
                                      gradient_checkpointing=False, device=device)
        self.vlm.load(self.checkpoint)
        self.vlm.eval()
        self.end_id = self.tok.convert_tokens_to_ids("<|im_end|>")

    def answer(self, records: list[dict], questions: list[str] | None = None, max_new_tokens: int = 96) -> list[str]:
        """Greedy answers for a batch of val records, to their own question or to `questions`."""
        prompts, images, cans = [], [], []
        for k, r in enumerate(records):
            if questions is not None:
                r = {**r, "texts": [{"user": questions[k], "assistant": ""}]}
            cams = []
            if self.exp.use_images:
                cams, ims = self.ds._images(r)
                images += ims
            prompts.append(self.ds.prompt_text(r, cams))
            cans.append(self.ds.can_tensor(self.ds._can_for(r)))
        # left padding: every prompt ends where generation starts
        inputs = self.processor(text=prompts, images=images or None, return_tensors="pt",
                                padding=True, padding_side="left")
        can_values = can_present = None
        if self.uses_can_encoder:
            can_values = torch.stack([v for v, _ in cans])
            can_present = torch.tensor([p for _, p in cans])
        out = self.vlm.generate(inputs, can_values, can_present, max_new_tokens=max_new_tokens, do_sample=False,
                                eos_token_id=self.end_id, pad_token_id=self.tok.pad_token_id)
        new_tokens = out[:, inputs["input_ids"].shape[1]:]
        return [self.tok.decode(t, skip_special_tokens=True).strip() for t in new_tokens]


def find_record(val_jsonl: Path, keyframe: str, category: str = "behavior") -> dict:
    """The keyframe's first question of `category`, or else its first question of any category."""
    first = None
    with open(val_jsonl) as f:
        for line in f:
            r = json.loads(line)
            if r["keyframe"] == keyframe:
                if r["category"] == category:
                    return r
                first = first or r
    if first is None:
        raise SystemExit(f"keyframe {keyframe} is not in {val_jsonl}")
    return first


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", type=Path, required=True, help="training output folder, e.g. storage/runs/image_can_5ep")
    ap.add_argument("--checkpoint", type=Path, default=None, help="default: the newest step_* in --run")
    ap.add_argument("--keyframe", required=True, help="a keyframe id from val.jsonl")
    ap.add_argument("--question", default=None, help="default: the keyframe's behavior question")
    ap.add_argument("--max-new-tokens", type=int, default=96)
    args = ap.parse_args()

    runner = Runner(args.run, args.checkpoint)
    rec = find_record(Path(runner.ds.jsonl), args.keyframe)
    question = args.question or rec["texts"][0]["user"]
    answer = runner.answer([rec], [question], max_new_tokens=args.max_new_tokens)[0]
    print(f"run:       {args.run} ({runner.experiment}, {runner.checkpoint.name})")
    print(f"CAN:       {rec.get('can')}")
    print(f"question:  {question}")
    print(f"model:     {answer}")
    if args.question is None:
        print(f"reference: {rec['texts'][0]['assistant']}")


if __name__ == "__main__":
    main()
