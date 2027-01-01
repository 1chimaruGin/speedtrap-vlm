# Training

```bash
python train.py --config configs/scale_up/image_can_512_10ep.yaml   # the headline model
python train.py --config configs/ablation/can_only.yaml --epochs 1  # a config, with an override
python train.py --experiment image_can                     # 1 epoch: 4 packs of 8 questions, gradient accumulation 2
python train.py --experiment image_can --resume auto       # continue from the newest checkpoint
python train.py --experiment image_can --resume auto --eval-only --val-batches 0   # val loss on all held-out scenes
```

**Configs.** Every reported run has a YAML file in `configs/` (`ablation/`, `history/`, `scale_up/`, and `comma2k19/` for the [comma2k19](DATA.md#5-comma2k19-highway-driving-questions-from-the-signals) runs). Its keys are `train.py` option names, and options on the command line override them. The settings each run actually used are also saved in its `config.json`.

Each run trains LoRA (r=16) on the language model and the vision-to-language projector; `--no-train-projector` freezes the projector. The vision encoder stays frozen. For `image_can`, `can_only`, `can_swapped` and the `*_hist` experiments it also trains the CAN encoder (`models/can_encoder.py`). This small MLP maps the normalized CAN values (4, or 22 with the 3-second history) to 4 vectors (`--can-tokens`), which replace the embeddings of 4 `<|can_pad|>` placeholder tokens in the prompt. Its output starts at the size of ordinary token embeddings (RMS 0.015), so the CAN tokens are neither invisible nor overwhelming at the start of training.

- **Question sampling:** each keyframe has about 93 questions, most of them perception questions about single objects. Each epoch uses at most 16 per keyframe (`--questions-per-keyframe`; `0` keeps all), spread as evenly as possible over the categories. Every keyframe has 1 behavior question, so a keyframe gives 1 behavior question and 5 each of perception, prediction and planning. Every keyframe is kept. Each epoch takes new questions: a keyframe goes through each category's questions in a fixed random order and repeats only after using them all, so 5 epochs cover 77% of all training questions (the single behavior question repeats every epoch). The choice depends only on `--sample-seed` (default 0), the epoch and the keyframe, so it is the same for every experiment and every training `--seed`. Validation always uses every question.

  | Category | All training questions | Per epoch with `--questions-per-keyframe 16` |
  | --- | ---: | ---: |
  | perception | 144,048 | 17,970 |
  | prediction | 109,090 | 17,970 |
  | planning | 77,786 | 17,970 |
  | behavior | 3,594 | 3,594 |
  | **total** | **334,518** | **57,504** |

- **Packing:** a training sample holds up to 8 questions of one keyframe (`--pack`) as one conversation, so the 6 camera images go through the model once per 8 questions instead of once per question. Every answer is labelled and comes after the same empty `<think></think>` block as at inference. The grouping is reshuffled every epoch. `--pack 1` trains one question per sample.
- **Validation:** always one question per sample, as at inference: loss on a fixed random subset of the held-out scenes, overall and per question category, every `--eval-every` steps.
- **Checkpoints:** saved under `storage/runs/<experiment>/step_*/` (LoRA, projector, CAN encoder, plus optimizer and data position for `--resume`). Only the newest 2 are kept. `finished.json` marks a run that reached its last step.
- **Pause and resume:** `kill <pid>` (SIGTERM) or `kill -USR1 <pid>` makes train.py save a checkpoint after the current step and exit with code 75; `--resume auto` continues at that exact step with the same data order. Resuming refuses a run trained with different settings (epochs, batch, learning rate, sampling, seed).
- **Several runs in a row:** `scripts/train_queue.py` runs experiments one after another in the background and can be paused, for example to free the GPU for something else:

  ```bash
  python scripts/train_queue.py start configs/ablation/*.yaml   # one run per config
  python scripts/train_queue.py start image_only can_text --suffix _5ep -- --epochs 5 --save-every 225   # or experiment names
  python scripts/train_queue.py status
  python scripts/train_queue.py pause    # checkpoint after the current step, stop, GPU free in seconds
  python scripts/train_queue.py start    # continue where it stopped; finished runs are skipped
  ```

  Its log is `storage/runs/queue.log`; each run's console output goes to `storage/runs/<run folder>.out`. On WSL, also keep Windows from sleeping while training: sleep pauses the whole Linux VM and with it the run.
- **Logs:** every logged step and validation goes to `log.jsonl`. With `--wandb` it also goes to Weights & Biases (run `wandb login` once); `scripts/wandb_import.py` copies finished runs there from their logs.
- **Pipeline (DVC):** `dvc.yaml` describes the whole project as stages, data → image cache → training → evaluation → figures, each with its inputs and outputs. `dvc dag` draws it, `dvc metrics show` lists every eval score, `dvc params diff` shows changed config values, and `dvc repro <stage>` rebuilds one result and whatever it depends on. DVC only records hashes here: the data's license keeps it out of any remote. Training stages take hours, so run them on purpose, one at a time.
- **Options:** `python train.py --help` lists them all (learning rates, steps or epochs, cameras, image size, seed).

Epoch time on the RTX 5070 Ti, 6 cameras at 384x224, batch 4 × gradient accumulation 2, measured over short runs of `image_can` (validation time not included):

| Questions per keyframe | Packing | Samples per epoch | Steps per epoch | Speed | Peak memory | One epoch |
| --- | --- | ---: | ---: | --- | --- | --- |
| 16 (default) | `--pack 8` (default) | 7,188 | 898 | 2.3 s/step, ~28 questions/s | 6.8 GiB | **~34 min** |
| 16 (default) | `--pack 1` | 57,504 | 7,188 | 1.4 s/step, ~6 questions/s | 6.4 GiB | ~2.7 h |
| all (`0`) | `--pack 8` | 43,343 | 5,417 | ~27 questions/s | 6.8 GiB | ~3.5 h |
| all (`0`) | `--pack 1` | 334,518 | 41,814 | ~6 questions/s | 5–6 GiB | ~15–16 h |

At `--image-size 512x288` (144 tokens per image instead of 84), the default setup takes 3.2 s/step, ~20 questions/s and 7.6 GiB: about 47 minutes per epoch. The 10-epoch headline run took 8 hours, including validation.

[← back to the README](../README.md)
