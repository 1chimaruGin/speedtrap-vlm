#!/usr/bin/env python3
"""How long are the sequences, and what batch size fits on this GPU?

1. Token lengths: prompt/answer/total token counts over a sample of records, per camera set and
   image size (no images are loaded; sequence_length() is exact for a fixed image size).
2. Memory: one real LoRA training step (bf16 model, frozen vision tower, gradient checkpointing,
   AdamW on the LoRA weights) on the longest records of the sample, at growing batch sizes,
   reporting peak GPU memory and step time until it runs out of memory.

    python scripts/probe_memory.py --data storage/processed --configs all:384x224,front:640x352
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import Collator, DriveLMDataset, load_processor, sequence_length, split_batch  # noqa: E402
from models import SpeedtrapVLM  # noqa: E402
from utils.losses import answer_only_loss  # noqa: E402

CAMS = {"all": None, "front": ["CAM_FRONT"]}


def pct(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("storage/processed"))
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--configs", default="all:384x224,all:448x256,front:384x224,front:640x352,front:768x448",
                    help="comma-separated camera_set:WxH")
    ap.add_argument("--sample", type=int, default=3000, help="records sampled for the length table")
    ap.add_argument("--batch-sizes", default="1,2,4,8,16")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--no-memory", action="store_true", help="only the length table")
    ap.add_argument("--loss", choices=["answer", "full"], default="answer",
                    help="answer: LM head only on labelled tokens (utils.losses); full: the model's own loss")
    args = ap.parse_args()

    manifest = json.loads((args.data / "manifest.json").read_text())
    train = args.data / "train.jsonl"
    configs = [(c.split(":")[0], tuple(int(x) for x in c.split(":")[1].split("x"))) for c in args.configs.split(",")]

    # ---------------------------------------------------------------- 1. lengths
    proc, can_id = load_processor(args.model, configs[0][1])
    base = DriveLMDataset(train, manifest["image_root"], proc, "image_only", image_size=configs[0][1])
    idx = random.Random(0).sample(range(len(base)), min(args.sample, len(base)))
    print(f"Token lengths over {len(idx)} random train records (image_only prompt):")
    print(f"  {'config':18s} {'img tok':>7s} {'prompt med':>10s} {'answer med/p99/max':>19s} {'total med':>9s} {'p99':>5s} {'max':>5s}")
    longest = {}
    for cams, size in configs:
        ds = DriveLMDataset(train, manifest["image_root"], proc, "image_only", image_size=size, cameras=CAMS[cams])
        ls = [sequence_length(ds, i) for i in idx]
        tot = [x["total"] for x in ls]
        ans = [x["answer"] for x in ls]
        print(f"  {cams + ' ' + 'x'.join(map(str, size)):18s} {ls[0]['image_tokens']:7d} {statistics.median(x['prompt'] for x in ls):10.0f} "
              f"{statistics.median(ans):7.0f}/{pct(ans, .99):4d}/{max(ans):4d}   {statistics.median(tot):9.0f} {pct(tot, .99):5d} {max(tot):5d}")
        longest[(cams, size)] = [i for _, i in sorted(zip(tot, idx), reverse=True)]
    if args.no_memory:
        return

    # ---------------------------------------------------------------- 2. memory
    dev = torch.device("cuda")
    vlm = SpeedtrapVLM.build(args.model, lora_r=args.lora_r, train_projector=False, device=dev)
    model = vlm.qwen
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nLoRA r={args.lora_r} on the language model: {trainable / 1e6:.1f}M trainable params; "
          f"weights on GPU: {torch.cuda.memory_allocated() / 2**30:.2f} GiB; GPU total {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    model.train()

    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    print(f"\n  loss={args.loss}; rows marked * went past the {total:.1f} GiB of GPU memory and spilled into shared system RAM (slow; treat as not fitting)")
    print(f"  {'config':18s} {'batch':>5s} {'seq len':>7s} {'peak GiB':>8s} {'step s':>6s}")
    for cams, size in configs:
        proc, can_id = load_processor(args.model, size)
        ds = DriveLMDataset(train, manifest["image_root"], proc, "image_only", image_size=size, cameras=CAMS[cams])
        collate = Collator(proc.tokenizer.pad_token_id, can_id)
        for bs in [int(b) for b in args.batch_sizes.split(",")]:
            batch, _ = split_batch(collate([ds[i] for i in longest[(cams, size)][:bs]]))  # worst case: longest records
            batch = vlm.to_device(batch)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                for step in range(2):  # second step includes optimizer state
                    torch.cuda.synchronize()
                    t = time.time()
                    loss = answer_only_loss(model, batch) if args.loss == "answer" else model(**batch).loss
                    loss.backward()
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.synchronize()
                    dt = time.time() - t
                peak = torch.cuda.max_memory_allocated() / 2**30
                flag = " *" if peak > total * 0.97 else ""
                print(f"  {cams + ' ' + 'x'.join(map(str, size)):18s} {bs:5d} {batch['input_ids'].shape[1]:7d} {peak:8.2f} {dt:6.2f}   loss {loss.item():.3f}{flag}")
                if flag:
                    break
            except torch.OutOfMemoryError:
                print(f"  {cams + ' ' + 'x'.join(map(str, size)):18s} {bs:5d} {batch['input_ids'].shape[1]:7d}      OOM")
                opt.zero_grad(set_to_none=True)
                del batch
                torch.cuda.empty_cache()
                break
            del batch, loss


if __name__ == "__main__":
    main()
