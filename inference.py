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
from contextlib import nullcontext
from pathlib import Path

import torch

from data import EXPERIMENTS, DriveLMDataset, load_processor
from models import CanEncoder, CanInjector, load_model, load_trainable


class _PrefillInjector(CanInjector):
    """CanInjector for generate(): writes the CAN vectors on the first forward pass (the prompt)
    only. Later passes embed one new token each and have no <|can_pad|> positions."""

    def _hook(self, module, args, out):
        if self._ctx is None:
            return out
        out = super()._hook(module, args, out)
        self._ctx = None
        return out


class Runner:
    """A trained run (LoRA + projector + CAN encoder) ready to generate answers."""

    def __init__(self, run_dir, checkpoint=None, data=None, device="cuda"):
        run_dir = Path(run_dir)
        cfg = json.loads((run_dir / "config.json").read_text())
        a = cfg["args"]
        self.experiment = a["experiment"]
        self.exp = EXPERIMENTS[self.experiment]
        ckpt = Path(checkpoint) if checkpoint else sorted(run_dir.glob("step_*[0-9]"))[-1]
        self.checkpoint = ckpt
        self.dev = torch.device(device)
        size = tuple(int(x) for x in a["image_size"].split("x"))
        data = Path(data or a["data"])
        manifest = json.loads((data / "manifest.json").read_text())
        cameras = None if a["cameras"] == "all" else (["CAM_FRONT"] if a["cameras"] == "front" else a["cameras"].split(","))
        self.proc, self.can_id = load_processor(a["model"], size)
        self.tok = self.proc.tokenizer
        # the dataset object builds prompts exactly as in training (and the can_swapped donor map)
        self.ds = DriveLMDataset(data / "val.jsonl", manifest["image_root"], self.proc, experiment=self.exp,
                                 can_stats=cfg["can_stats"], image_size=size, cameras=cameras,
                                 image_cache=a.get("image_cache") if a.get("image_cache") not in (None, "None") else None,
                                 can_token_id=self.can_id, swap_seed=a["seed"],
                                 n_can_tokens=a.get("can_tokens", 1))
        self.model = load_model(a["model"], lora_r=a["lora_r"], train_projector=not a["no_train_projector"],
                                gradient_checkpointing=False, device=self.dev)
        load_trainable(self.model, torch.load(ckpt / "trainable.pt", map_location="cpu"))
        self.model.eval()
        self.injector = None
        if self.exp.can_mode == "tensor":
            hidden = self.model.get_input_embeddings().weight.shape[1]
            enc = CanEncoder(hidden, n_tokens=a.get("can_tokens", 1)).to(self.dev)
            enc.load_state_dict(torch.load(ckpt / "can_encoder.pt", map_location="cpu"))
            self.injector = _PrefillInjector(self.model, enc.eval())
        self.end_id = self.tok.convert_tokens_to_ids("<|im_end|>")

    @torch.no_grad()
    def answer(self, records: list[dict], questions: list[str] | None = None, max_new_tokens: int = 96) -> list[str]:
        """Greedy answers for a batch of val records (their own question, or `questions`)."""
        prompts, images, cans = [], [], []
        for k, r in enumerate(records):
            if questions is not None:
                r = {**r, "texts": [{"user": questions[k], "assistant": ""}]}
            if self.exp.use_images:
                cams, ims = self.ds._images(r)
                images += ims
            else:
                cams = []
            prompts.append(self.ds.prompt_text(r, cams))
            cans.append(self.ds.can_tensor(self.ds._can_for(r)))
        enc = self.proc(text=prompts, images=images or None, return_tensors="pt", padding=True, padding_side="left")
        enc = {k: v.to(self.dev) for k, v in enc.items()}
        if "pixel_values" in enc:
            enc["pixel_values"] = enc["pixel_values"].to(torch.bfloat16)
        ctx = nullcontext()
        if self.injector is not None:
            values = torch.stack([c[0] for c in cans]).to(self.dev)
            present = torch.tensor([c[1] for c in cans], device=self.dev)
            ctx = self.injector(values, present, enc["input_ids"] == self.can_id)
        with torch.autocast("cuda", dtype=torch.bfloat16), ctx:
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                      eos_token_id=self.end_id, pad_token_id=self.tok.pad_token_id)
        new = out[:, enc["input_ids"].shape[1]:]
        return [self.tok.decode(t, skip_special_tokens=True).strip() for t in new]


def find_record(val_jsonl: Path, keyframe: str, category: str = "behavior") -> dict:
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
    q = args.question or rec["texts"][0]["user"]
    ans = runner.answer([rec], [q], max_new_tokens=args.max_new_tokens)[0]
    print(f"run:       {args.run} ({runner.experiment}, {runner.checkpoint.name})")
    print(f"CAN:       {rec.get('can')}")
    print(f"question:  {q}")
    print(f"model:     {ans}")
    if args.question is None:
        print(f"reference: {rec['texts'][0]['assistant']}")


if __name__ == "__main__":
    main()
