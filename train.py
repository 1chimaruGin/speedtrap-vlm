#!/usr/bin/env python3
"""LoRA fine-tuning of Qwen3.5 on DriveLM-nuScenes, for each experiment of data.EXPERIMENTS.

What is trained:
    LoRA (r=16) on the language model      always
    vision-to-language projector            unless --no-train-projector (the vision encoder stays frozen)
    CAN encoder (models.CanEncoder)         for experiments that feed CAN as vectors (image_can,
                                            can_only, can_swapped, *_hist); --can-tokens vectors

Each epoch uses at most --questions-per-keyframe questions of each keyframe (default 16, spread
evenly over the question categories, new ones each epoch, chosen by --sample-seed; every keyframe
is kept; 0 = all). The loss is on answer tokens only (utils.answer_only_loss). Training packs up to
--pack questions of the same keyframe into one sample (images encoded once; regrouped every epoch);
--pack 1 trains one question per sample. Validation asks one question per sample, as at inference,
and reports the loss overall and per question category on a fixed random subset of the held-out
scenes.

    python train.py --config configs/scale_up/image_can_512_10ep.yaml   # the headline model
    python train.py --experiment image_can                         # 1 epoch, 4 packs of 8 questions x accumulation 2
    python train.py --experiment image_can --resume auto           # continue from the newest checkpoint
    python train.py --experiment image_can --resume auto --eval-only --val-batches 0   # full val loss

A config file (configs/*.yaml) sets any of the options below by their names (image_size: 512x288);
options given on the command line override it.

Pausing: send SIGUSR1 or SIGTERM (kill <pid>) and the run saves a checkpoint after the current
optimizer step, then exits with code 75; --resume auto continues from there. scripts/train_queue.py
does this for you and runs several experiments in a row.

Output (--output-dir, default storage/runs/<experiment>):
    config.json           arguments, CAN normalization stats, dataset manifest checksums
    log.jsonl             one line per log interval and per validation
    step_000500/          checkpoint: trainable.pt (LoRA + projector), can_encoder.pt, state.pt
                          (optimizer, scheduler, data position, RNG) - only the newest --keep are kept
    finished.json         written when training has reached its last step
    wandb_run.json        with --wandb: the W&B run this folder logs to (utils/tracking.py)

Code layout: parse_args() reads the command line; Trainer builds the data, the model and the
optimizer, and has validate(), train() and the checkpoint methods; the small classes before it
(EpochSampler, Logger, PauseRequest, ThroughputMeter) each do one job for the Trainer.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import signal
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import Sampler, Subset

from data import (
    EXPERIMENTS,
    DriveLMDataset,
    camera_list,
    compute_can_stats,
    load_processor,
    make_loader,
    parse_image_size,
)
from models import SpeedtrapVLM
from utils.tracking import PROJECT, Tracker

PAUSED_EXIT = 75  # exit code after a pause request (SIGUSR1 / SIGTERM): checkpoint saved, resumable
VAL_SUBSET_SEED = 1234  # the validation subset is the same for every run and --seed

# Settings a resumed run must share with the saved one: the saved data position and learning-rate
# schedule only mean something with the same values. (name, value assumed for configs written
# before the setting existed; None = do not check configs that lack it)
MUST_MATCH_ON_RESUME = (("questions_per_keyframe", 0), ("sample_seed", 0), ("pack", 1), ("epochs", None),
                        ("max_steps", None), ("batch_size", None), ("grad_accum", None), ("seed", None),
                        ("lr", None))


# ============================================================================ command line
def load_config(path: Path) -> dict:
    """A YAML config: train.py option names (dashes or underscores) mapped to their values."""
    import yaml

    cfg = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: expected a mapping of option names to values")
    return {k.replace("-", "_"): v for k, v in cfg.items()}


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", type=Path, default=None,
                    help="YAML file of option values (configs/); options on the command line override it")
    ap.add_argument("--experiment", default=None, help=f"one of: {', '.join(EXPERIMENTS)}")
    ap.add_argument("--data", type=Path, default=Path("storage/processed"), help="output folder of data/build_dataset.py")
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--image-size", default="384x224", help="WxH, multiples of 32")
    ap.add_argument("--cameras", default="all", help="all, front, or a comma-separated list such as CAM_FRONT,CAM_BACK")
    ap.add_argument("--image-cache", type=Path, default=None, help="default: storage/cache/<image-size> if it exists")
    ap.add_argument("--output-dir", type=Path, default=None, help="default: storage/runs/<experiment>")
    # schedule
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=0, help="optimizer steps; overrides --epochs when > 0")
    ap.add_argument("--questions-per-keyframe", type=int, default=16,
                    help="per epoch, train on at most this many questions of each keyframe, spread evenly "
                         "over the categories, new ones each epoch; 0 = all. Validation always uses every question")
    ap.add_argument("--sample-seed", type=int, default=0,
                    help="seed for --questions-per-keyframe; kept apart from --seed so every experiment "
                         "and training seed sees the same questions")
    ap.add_argument("--pack", type=int, default=8, help="questions of one keyframe per training sample; 1 = no packing")
    ap.add_argument("--batch-size", type=int, default=4, help="samples (packs) per micro-batch")
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4, help="LoRA learning rate")
    ap.add_argument("--projector-lr", type=float, default=2e-5)
    ap.add_argument("--can-lr", type=float, default=1e-3, help="CAN encoder learning rate")
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    # model
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--no-train-projector", action="store_true")
    ap.add_argument("--can-tokens", type=int, default=4,
                    help="<|can_pad|> placeholders, each filled with its own CAN encoder output vector")
    ap.add_argument("--max-length", type=int, default=4096)
    # bookkeeping
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--log-every", type=int, default=10, help="optimizer steps")
    ap.add_argument("--eval-every", type=int, default=500, help="optimizer steps; 0 = only at the end")
    ap.add_argument("--val-batches", type=int, default=100, help="validation batches (fixed random subset); 0 = all of val")
    ap.add_argument("--no-eval-at-start", action="store_true")
    ap.add_argument("--save-every", type=int, default=1000, help="optimizer steps; a checkpoint is always saved at the end")
    ap.add_argument("--keep", type=int, default=2, help="checkpoints kept")
    ap.add_argument("--resume", default=None, help="checkpoint folder, or 'auto' for the newest in --output-dir")
    ap.add_argument("--eval-only", action="store_true", help="load --resume (if given), run validation, exit")
    ap.add_argument("--wandb", action="store_true", help="also log to Weights & Biases (run `wandb login` once)")
    ap.add_argument("--wandb-project", default=PROJECT)
    ap.add_argument("--wandb-entity", default=None, help="W&B user or team; default: your default entity")
    pre, _ = ap.parse_known_args(argv)
    if pre.config:
        cfg = load_config(pre.config)
        known = {a.dest for a in ap._actions}
        unknown = sorted(set(cfg) - known - {"config"})
        if unknown:
            ap.error(f"{pre.config}: unknown option(s) {', '.join(unknown)}")
        ap.set_defaults(**cfg)  # string values go through each option's type, like command-line values
    args = ap.parse_args(argv)
    if args.experiment not in EXPERIMENTS:
        ap.error(f"--experiment (or `experiment:` in the config) must be one of: {', '.join(EXPERIMENTS)}")
    args.output_dir = args.output_dir or Path("storage/runs") / args.experiment
    args.size = parse_image_size(args.image_size)
    if args.image_cache is None:
        cache = Path("storage/cache") / args.image_size
        args.image_cache = cache if cache.exists() else None
    return args


# ============================================================================ helpers
class EpochSampler(Sampler):
    """A fixed random order per (seed, epoch), started at an offset: resuming replays the same order."""

    def __init__(self, n: int, seed: int):
        self.n, self.seed, self.epoch, self.skip = n, seed, 0, 0

    def set(self, epoch: int, skip: int = 0) -> None:
        self.epoch, self.skip = epoch, skip

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed * 100_003 + self.epoch)
        return iter(torch.randperm(self.n, generator=g)[self.skip:].tolist())

    def __len__(self):
        return self.n - self.skip


def warmup_cosine(warmup: int, total: int, floor: float = 0.1):
    """Learning-rate factor per step: linear warmup to 1, then cosine down to `floor`."""
    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, total - warmup))
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))
    return factor


class Logger:
    """Appends one JSON line per record to log.jsonl, prints it, and hands it to the tracker (W&B)."""

    def __init__(self, path: Path, tracker: Tracker | None = None):
        self.path = path
        self.tracker = tracker

    def __call__(self, kind: str, **rec) -> None:
        rec = {"kind": kind, "time": round(time.time(), 1), **rec}
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if self.tracker is not None:
            self.tracker.log(rec)
        shown = " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                         for k, v in rec.items() if k not in ("kind", "time"))
        print(f"[{kind}] {shown}", flush=True)


class PauseRequest:
    """Turns SIGUSR1 / SIGTERM into a flag the training loop checks after each optimizer step."""

    def __init__(self):
        self.requested = False
        for sig in (signal.SIGUSR1, signal.SIGTERM):
            signal.signal(sig, self._handle)

    def _handle(self, signum, frame):
        if not self.requested:
            print(f"signal {signum}: saving a checkpoint after the current step, then stopping", flush=True)
        self.requested = True


class ThroughputMeter:
    """Mean loss and samples / questions per second since the last log line."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.loss_sum, self.batches, self.samples, self.questions, self.start = 0.0, 0, 0, 0, time.time()

    def add(self, loss: float, batch: dict) -> None:
        self.loss_sum += loss
        self.batches += 1
        self.samples += len(batch["ids"])
        self.questions += sum(batch["n_questions"])

    def summary(self) -> dict:
        dt = time.time() - self.start
        return {"loss": self.loss_sum / max(self.batches, 1), "samples_per_s": self.samples / dt,
                "questions_per_s": self.questions / dt}


def newest_checkpoint(folder: Path) -> Path | None:
    steps = sorted(folder.glob("step_*"))
    return steps[-1] if steps else None


# ============================================================================ trainer
class Trainer:
    """One training run: built from the arguments, then validate() or train()."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.exp = EXPERIMENTS[args.experiment]
        self.out: Path = args.output_dir
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True

        if args.resume == "auto":
            self.resume_from = newest_checkpoint(self.out)
            if self.resume_from is None:
                print(f"--resume auto: no checkpoint in {self.out}, starting fresh")
        else:
            self.resume_from = Path(args.resume) if args.resume else None
        self.out.mkdir(parents=True, exist_ok=True)
        self.log = Logger(self.out / "log.jsonl")
        self.config_path = self.out / "config.json"

        # position in training; a checkpoint restores these
        self.step = self.epoch = self.micro_in_epoch = 0

        self._build_data()
        self._build_model()
        self._build_optimizer()
        if self.resume_from:
            self.load_checkpoint(self.resume_from)
        if not self.resume_from or not self.config_path.exists():
            self._write_config()
        config = json.loads(self.config_path.read_text())
        group = args.config.parent.name if args.config else None  # ablation / history / scale_up
        self.tracker = Tracker(self.out, args.wandb, project=args.wandb_project, entity=args.wandb_entity,
                               config={**config, "config_file": str(args.config) if args.config else None},
                               group=group)
        self.log.tracker = self.tracker

    # ------------------------------------------------------------------ setup
    def _saved_config(self) -> dict | None:
        """config.json of the run being resumed, after checking it matches these arguments."""
        if not (self.resume_from and self.config_path.exists()):
            return None
        a, saved = self.args, json.loads(self.config_path.read_text())
        old = saved["args"]
        if old["experiment"] != a.experiment:
            sys.exit(f"{self.out} holds a {old['experiment']} run, not {a.experiment}")
        if self.exp.can_mode == "tensor" and old.get("can_tokens", 1) != a.can_tokens:  # sets the encoder's shape
            sys.exit(f"{self.out} was trained with --can-tokens {old.get('can_tokens', 1)}, not {a.can_tokens}")
        if not a.eval_only:
            for name, old_default in MUST_MATCH_ON_RESUME:
                if old_default is None and name not in old:
                    continue
                if old.get(name, old_default) != getattr(a, name):
                    sys.exit(f"{self.out} was trained with --{name.replace('_', '-')} "
                             f"{old.get(name, old_default)}, not {getattr(a, name)}")
        return saved

    def _build_data(self) -> None:
        a = self.args
        self.manifest = json.loads((a.data / "manifest.json").read_text())
        saved = self._saved_config()
        # a resumed run keeps the CAN normalization it was trained with
        self.can_stats = saved["can_stats"] if saved else compute_can_stats(a.data / "train.jsonl")
        self.processor, self.can_token_id = load_processor(a.model, a.size)

        common = dict(processor=self.processor, experiment=self.exp, can_stats=self.can_stats, image_size=a.size,
                      cameras=camera_list(a.cameras), image_cache=a.image_cache, can_token_id=self.can_token_id,
                      max_length=a.max_length, swap_seed=a.seed, n_can_tokens=a.can_tokens)
        image_root = self.manifest["image_root"]
        self.train_ds = DriveLMDataset(a.data / "train.jsonl", image_root, pack=a.pack, pack_seed=a.seed,
                                       questions_per_keyframe=a.questions_per_keyframe,
                                       sample_seed=a.sample_seed, **common)
        self.val_ds = DriveLMDataset(a.data / "val.jsonl", image_root, **common)

        val_idx = list(range(len(self.val_ds)))
        random.Random(VAL_SUBSET_SEED).shuffle(val_idx)
        if a.val_batches:
            val_idx = val_idx[: a.val_batches * a.batch_size]
        self.val_loader = make_loader(Subset(self.val_ds, sorted(val_idx)), batch_size=a.batch_size,
                                      num_workers=min(a.num_workers, 2))

        self.micro_per_epoch = len(self.train_ds) // a.batch_size
        self.steps_per_epoch = self.micro_per_epoch // a.grad_accum
        self.total_steps = a.max_steps or max(1, int(a.epochs * self.steps_per_epoch))
        self.sampler = EpochSampler(len(self.train_ds), a.seed)
        # workers restart every epoch, so they see the regrouping done by train_ds.set_epoch()
        self.train_loader = make_loader(self.train_ds, batch_size=a.batch_size, num_workers=a.num_workers,
                                        sampler=self.sampler, drop_last=True, persistent_workers=False)

    def _build_model(self) -> None:
        a = self.args
        uses_can_encoder = self.exp.can_mode == "tensor"
        self.vlm = SpeedtrapVLM.build(a.model, lora_r=a.lora_r, train_projector=not a.no_train_projector,
                                      can_inputs=self.train_ds.n_can_inputs if uses_can_encoder else 0,
                                      can_tokens=a.can_tokens, can_token_id=self.can_token_id, device="cuda")

    def _build_optimizer(self) -> None:
        a = self.args
        self.groups = self.vlm.param_groups(lr=a.lr, projector_lr=a.projector_lr, can_lr=a.can_lr)
        self.trainable_params = {g["name"]: sum(p.numel() for p in g["params"]) for g in self.groups}
        self.optimizer = torch.optim.AdamW(self.groups, weight_decay=a.weight_decay, betas=(0.9, 0.999))
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, warmup_cosine(a.warmup_steps, self.total_steps))

    def _write_config(self) -> None:
        a, ds = self.args, self.train_ds
        self.config_path.write_text(json.dumps({
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
            "experiment": vars(self.exp),
            "can_stats": self.can_stats, "can_inputs": ds.n_can_inputs, "trainable_params": self.trainable_params,
            "train_questions_per_epoch": ds.n_questions, "train_questions_all": len(ds.offsets),
            "train_questions_per_epoch_by_category": dict(ds.category_counts),
            "train_questions_all_by_category": dict(ds.category_counts_all),
            "train_samples": len(ds), "val_records": len(self.val_ds),
            "steps_per_epoch": self.steps_per_epoch,
            "data_manifest": {k: self.manifest.get(k) for k in ("source_qa", "source_qa_sha256", "cameras", "seed", "counts")},
        }, indent=1))

    def print_summary(self) -> None:
        a, ds = self.args, self.train_ds
        print(f"{a.experiment}: {ds.n_questions} of {len(ds.offsets)} train questions per epoch "
              f"(at most {a.questions_per_keyframe or 'all'} per keyframe) in {len(ds)} samples (pack {a.pack}); "
              f"{len(self.val_ds)} val questions ({len(self.val_loader.dataset)} used for val); "
              f"batch {a.batch_size} x accumulation {a.grad_accum}; {self.steps_per_epoch} optimizer steps per epoch; "
              f"training {self.total_steps} steps; trainable params {self.trainable_params}")

    # ------------------------------------------------------------------ checkpoints
    def save_checkpoint(self) -> None:
        """step_XXXXXX/ with the trained weights and everything needed to resume. Written to a .tmp
        folder first, so a crash never leaves half a checkpoint; only the newest --keep are kept."""
        ckpt = self.out / f"step_{self.step:06d}"
        tmp = ckpt.with_name(ckpt.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        self.vlm.save(tmp)
        torch.save({"optimizer": self.optimizer.state_dict(), "scheduler": self.scheduler.state_dict(),
                    "step": self.step, "epoch": self.epoch, "micro_in_epoch": self.micro_in_epoch,
                    "rng": {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(),
                            "python": random.getstate()}},
                   tmp / "state.pt")
        shutil.rmtree(ckpt, ignore_errors=True)
        tmp.rename(ckpt)
        for old in sorted(self.out.glob("step_*[0-9]"))[:-self.args.keep]:
            shutil.rmtree(old)
        print(f"saved {ckpt}", flush=True)

    def load_checkpoint(self, ckpt: Path) -> None:
        """Weights always; with --eval-only only the weights, otherwise also the optimizer,
        schedule, data position and random state, so training continues exactly."""
        self.vlm.load(ckpt)
        state = torch.load(ckpt / "state.pt", map_location="cpu", weights_only=False)
        self.step = state["step"]
        if not self.args.eval_only:
            self.optimizer.load_state_dict(state["optimizer"])
            self.scheduler.load_state_dict(state["scheduler"])
            self.epoch, self.micro_in_epoch = state["epoch"], state["micro_in_epoch"]
            torch.set_rng_state(state["rng"]["torch"])
            torch.cuda.set_rng_state(state["rng"]["cuda"])
            random.setstate(state["rng"]["python"])
        print(f"resumed from {ckpt} at step {self.step}")

    # ------------------------------------------------------------------ validation
    @torch.no_grad()
    def validate(self) -> dict:
        """Loss per answer token on the validation subset, overall and per question category."""
        self.vlm.eval()
        total = {"loss": 0.0, "tokens": 0}
        by_cat: dict[str, dict] = {}
        start = time.time()
        for batch in self.val_loader:
            _, sums, counts = self.vlm.loss(batch, per_sample=True)
            for cat, s, n in zip(batch["categories"], sums.tolist(), counts.tolist()):
                c = by_cat.setdefault(cat, {"loss": 0.0, "tokens": 0})
                c["loss"] += s
                c["tokens"] += n
                total["loss"] += s
                total["tokens"] += n
        self.vlm.train()
        rec = {"step": self.step, "val_loss": total["loss"] / max(total["tokens"], 1), "val_tokens": int(total["tokens"]),
               "val_samples": len(self.val_loader.dataset), "seconds": round(time.time() - start, 1)}
        rec.update({f"val_loss_{cat}": c["loss"] / max(c["tokens"], 1) for cat, c in sorted(by_cat.items())})
        self.log("val", **rec)
        return rec

    # ------------------------------------------------------------------ training
    def train(self) -> None:
        a = self.args
        if self.step == 0 and not a.no_eval_at_start:
            self.validate()
        pause = PauseRequest()
        meter = ThroughputMeter()
        self.vlm.train()
        self.optimizer.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        batches_per_epoch = self.steps_per_epoch * a.grad_accum  # leftover batches at the end of an epoch are not used

        while self.step < self.total_steps:
            if self.micro_in_epoch >= batches_per_epoch:
                self.epoch, self.micro_in_epoch = self.epoch + 1, 0
            self.train_ds.set_epoch(self.epoch)
            self.sampler.set(self.epoch, skip=self.micro_in_epoch * a.batch_size)
            for batch in self.train_loader:
                loss = self.vlm.loss(batch)
                (loss / a.grad_accum).backward()
                meter.add(loss.item(), batch)
                self.micro_in_epoch += 1
                if self.micro_in_epoch % a.grad_accum:
                    continue  # keep accumulating gradients
                grad_norm = self._optimizer_step()
                self._after_step(grad_norm, meter, pause)
                if self.step >= self.total_steps or self.micro_in_epoch >= batches_per_epoch:
                    break
        (self.out / "finished.json").write_text(json.dumps({"step": self.step, "time": round(time.time(), 1)}))
        self.tracker.finish()
        print(f"finished: {self.out}", flush=True)

    def _optimizer_step(self) -> float:
        params = [p for g in self.groups for p in g["params"]]
        grad_norm = torch.nn.utils.clip_grad_norm_(params, self.args.max_grad_norm)
        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.step += 1
        return float(grad_norm)

    def _after_step(self, grad_norm: float, meter: ThroughputMeter, pause: PauseRequest) -> None:
        """Log, validate and save on their schedules; on a pause request save and exit."""
        a = self.args
        last = self.step >= self.total_steps
        if self.step % a.log_every == 0 or last:
            m = meter.summary()
            self.log("train", step=self.step, epoch=round(self.epoch + self.micro_in_epoch / self.micro_per_epoch, 4),
                     loss=m["loss"], lr=self.scheduler.get_last_lr()[0], grad_norm=grad_norm,
                     samples_per_s=m["samples_per_s"], questions_per_s=m["questions_per_s"],
                     peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2))
            meter.reset()
        if (a.eval_every and self.step % a.eval_every == 0) or last:
            self.validate()
        saved = (a.save_every and self.step % a.save_every == 0) or last
        if saved:
            self.save_checkpoint()
        if pause.requested and not last:
            if not saved:
                self.save_checkpoint()
            self.log("paused", step=self.step, epoch=self.epoch, micro_in_epoch=self.micro_in_epoch)
            self.tracker.finish()  # resuming continues the same W&B run (wandb_run.json)
            sys.exit(PAUSED_EXIT)


def main(argv=None):
    trainer = Trainer(parse_args(argv))
    trainer.print_summary()
    if trainer.args.eval_only:
        trainer.validate()
        trainer.tracker.finish()
    else:
        trainer.train()


if __name__ == "__main__":
    main()
