#!/usr/bin/env python3
"""Load a batch from the JSONL for each experiment, print tensor shapes, and decode one example
with every labelled span (the answers the loss is on) marked ⟦like this⟧. Without packing it also
checks sequence_length() against the real processor output.

    python scripts/inspect_batch.py --data storage/processed --experiments image_only,image_can
    python scripts/inspect_batch.py --data storage/processed --experiments image_can --pack 8
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import (  # noqa: E402
    EXPERIMENTS,
    IGNORE_INDEX,
    Collator,
    DriveLMDataset,
    compute_can_stats,
    load_processor,
    sequence_length,
    split_batch,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("storage/processed"), help="output folder of build_dataset.py")
    ap.add_argument("--split", default="train")
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--image-size", default="384x224", help="WxH, multiples of 32")
    ap.add_argument("--experiments", default=",".join(EXPERIMENTS))
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--show", type=int, default=0, help="index in the batch to decode")
    ap.add_argument("--pack", type=int, default=1, help="questions per sample, as in train.py --pack")
    args = ap.parse_args()

    size = tuple(int(x) for x in args.image_size.split("x"))
    manifest = json.loads((args.data / "manifest.json").read_text())
    stats = compute_can_stats(args.data / "train.jsonl")
    print("CAN stats (train keyframes):", {k: (round(stats["mean"][k], 3), round(stats["std"][k], 3)) for k in stats["fields"]})
    proc, can_id = load_processor(args.model, size)
    collate = Collator(proc.tokenizer.pad_token_id, can_id)

    for name in args.experiments.split(","):
        ds = DriveLMDataset(args.data / f"{args.split}.jsonl", manifest["image_root"], proc, name,
                            can_stats=stats, image_size=size, can_token_id=can_id, pack=args.pack)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate, num_workers=0)
        batch = next(iter(loader))
        inputs, extras = split_batch(batch)
        print(f"\n=== {name}  ({ds.n_questions} questions in {len(ds)} samples, pack {args.pack})  {EXPERIMENTS[name]}")
        for k, v in {**inputs, **extras}.items():
            print(f"  {k:16s} {tuple(v.shape) if torch.is_tensor(v) else v} {v.dtype if torch.is_tensor(v) else ''}")
        for b in range(len(batch["ids"]) if args.pack == 1 else 0):  # the estimate covers single questions only
            est = sequence_length(ds, b)
            real = int(batch["attention_mask"][b].sum())
            n_lab = int((batch["labels"][b] != IGNORE_INDEX).sum())
            assert est["total"] == real, f"length estimate {est} != real {real}"
            assert est["answer"] == n_lab, f"answer estimate {est['answer']} != labelled {n_lab}"
        print(f"  lengths: {batch['attention_mask'].sum(1).tolist()}  labelled: {(batch['labels'] != IGNORE_INDEX).sum(1).tolist()}"
              + ("  (estimates match)" if args.pack == 1 else ""))

        b = args.show
        ids = batch["input_ids"][b][batch["attention_mask"][b].bool()].tolist()
        labelled = (batch["labels"][b][: len(ids)] != IGNORE_INDEX).tolist()
        spans, start = [], 0  # runs of prompt tokens and of labelled tokens
        for i in range(1, len(ids) + 1):
            if i == len(ids) or labelled[i] != labelled[start]:
                text = proc.tokenizer.decode(ids[start:i], skip_special_tokens=False)
                spans.append(f"⟦{text}⟧" if labelled[start] else text)
                start = i
        text = re.sub(r"(?:<\|image_pad\|>)+", lambda m: f"<|image_pad|>×{m.group(0).count('<|image_pad|>')}", "".join(spans))
        print(f"  --- example {batch['ids'][b]} ({batch['categories'][b]}, {batch['n_questions'][b]} questions): "
              f"{len(ids)} tokens, labels start at {labelled.index(True)}")
        print("  " + text.replace("\n", "\n  "))
        if "can_values" in extras:
            print(f"  can_values[{b}] = {[round(x, 3) for x in extras['can_values'][b].tolist()]}  "
                  f"can_token positions = {extras['can_token_mask'][b].nonzero().flatten().tolist()}")


if __name__ == "__main__":
    main()
