"""Batching: the collator that pads items from DriveLMDataset, and a DataLoader built with it."""
from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import DataLoader

from .dataset import IGNORE_INDEX


class Collator:
    """Right-pads a list of items into a batch.

    Model inputs: input_ids, attention_mask, labels, pixel_values, image_grid_thw (+ any other
    processor outputs). CAN encoder inputs: can_values [B, 4], can_present [B], can_token_mask [B, L]
    (True at <|can_pad|> positions). Bookkeeping: ids, categories. Pop the non-model keys before
    calling the model, or use split_batch().
    """

    def __init__(self, pad_token_id: int, can_token_id: int | None = None):
        self.pad = pad_token_id
        self.can_token_id = can_token_id

    def __call__(self, items: list[dict]) -> dict[str, Any]:
        L = max(len(it["input_ids"]) for it in items)
        B = len(items)
        input_ids = torch.full((B, L), self.pad, dtype=torch.long)
        labels = torch.full((B, L), IGNORE_INDEX, dtype=torch.long)
        attn = torch.zeros((B, L), dtype=torch.long)
        for b, it in enumerate(items):
            n = len(it["input_ids"])
            input_ids[b, :n], labels[b, :n], attn[b, :n] = it["input_ids"], it["labels"], 1
        batch = {"input_ids": input_ids, "attention_mask": attn, "labels": labels}
        skip = {"input_ids", "labels", "id", "category", "truncated", "n_questions", "can_values", "can_present"}
        for k in items[0]:
            if k in skip:
                continue
            vals = [it[k] for it in items if it.get(k) is not None]
            if not vals:
                continue
            if vals[0].dim() == 1 and len(vals[0]) == len(items[0]["input_ids"]):  # per-token extra
                t = torch.zeros((B, L), dtype=vals[0].dtype)
                for b, it in enumerate(items):
                    t[b, : len(it[k])] = it[k]
                batch[k] = t
            else:  # pixel_values [patches, D] and image_grid_thw [images, 3]: concatenate
                batch[k] = torch.cat(vals, dim=0)
        if "can_values" in items[0]:
            batch["can_values"] = torch.stack([it["can_values"] for it in items])
            batch["can_present"] = torch.tensor([it["can_present"] for it in items])
            if self.can_token_id is not None:
                batch["can_token_mask"] = input_ids == self.can_token_id
        batch["ids"] = [it["id"] for it in items]
        batch["categories"] = [it["category"] for it in items]
        batch["n_questions"] = [it.get("n_questions", 1) for it in items]
        return batch


NON_MODEL_KEYS = ("can_values", "can_present", "can_token_mask", "ids", "categories", "n_questions")


def split_batch(batch: dict) -> tuple[dict, dict]:
    """(model inputs, extras) so that model(**inputs) works."""
    extras = {k: batch[k] for k in NON_MODEL_KEYS if k in batch}
    return {k: v for k, v in batch.items() if k not in NON_MODEL_KEYS}, extras


def make_loader(ds, batch_size: int, shuffle: bool = False, num_workers: int = 4, **kwargs) -> DataLoader:
    """DataLoader over a DriveLMDataset (or a Subset of one) with the matching Collator."""
    base = ds.dataset if isinstance(ds, torch.utils.data.Subset) else ds
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      collate_fn=Collator(base.tok.pad_token_id, base.can_token_id),
                      **{"persistent_workers": num_workers > 0, **kwargs})
