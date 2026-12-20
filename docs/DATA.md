# Data: download, build and load

Training data is [DriveLM-nuScenes](https://huggingface.co/datasets/OpenDriveLab/DriveLM) (QA pairs on nuScenes keyframes, six cameras each) joined with the [nuScenes CAN bus expansion](https://www.nuscenes.org/nuscenes#download) for speed, acceleration, yaw rate and steering. Plan for about 18 GB, or about 12 GB once the archives are deleted.

## 1. Accounts (one time)

- Hugging Face: accept the DriveLM terms at <https://huggingface.co/datasets/OpenDriveLab/DriveLM>, then log in:

  ```bash
  pip install -r requirements-data.txt
  hf auth login            # or export HF_TOKEN=...
  ```

- nuScenes: create a free account at <https://www.nuscenes.org> and download, from the Download page:
  - **CAN bus expansion** → `can_bus.zip`
  - **Full dataset (v1.0) → Trainval → Metadata** → `v1.0-trainval_meta.tgz` (any region mirror)

## 2. Download and lay out the files

```bash
# Optional: keep the data on another drive and point the repo at it
#   mkdir -p /mnt/d/datasets/drivelm && mkdir -p storage && ln -s /mnt/d/datasets/drivelm storage/drivelm
python scripts/prepare_data.py --nuscenes-archives ~/Downloads
```

This downloads the DriveLM QA files and image subset (pinned to a fixed dataset revision), unpacks the images into `storage/drivelm/nuscenes/samples/`, copies and unpacks the two nuScenes archives, and checks the result: 4,871 images per camera, and every image path in the QA files present. It is safe to re-run; finished steps are skipped. Without the nuScenes archives it stops after the DriveLM part and prints where to put them. `--root` (or `DRIVELM_ROOT`) changes the dataset folder.

## 3. Build the training records

```bash
python data/build_dataset.py                    # all 6 cameras -> storage/processed/
python data/build_dataset.py --cameras front --out-dir storage/processed_front
```

Writes `train.jsonl`, `val.jsonl` and `manifest.json`: one record per QA pair, with image paths, the CAN values nearest the keyframe in time, the question and answer, and the scene, keyframe and category. Train and val are split by scene (10% of scenes held out, `--seed 0`). DriveLM's own val file has no answers; `--official-val` converts it separately for challenge submissions. By default, scenes without CAN data are dropped (`--no-can keep` keeps them with `can: null`). Each record also carries a short CAN history, `can.history`: speed and acceleration every 0.5 s back to 3 s before the keyframe (`--history 3.0,0.5`; `0,0` turns it off). It uses only records from before the keyframe, as a car would have them. A step is `null` where the log has no record within 100 ms, which happens mostly at the first keyframe of a scene: the 3-second step is missing for 627 of 3,982 keyframes, the 1-second step for 14. `python data/build_dataset.py --help` lists all options. The converter needs only the Python standard library; run it as a file path, as above, not as `python -m data.build_dataset`, which would import the training code and need torch.

`storage/` is in `.gitignore`; nothing under it is committed.

## 4. Load it for training

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # CUDA build for your GPU
pip install -r requirements-train.txt
python scripts/cache_images.py --size 384x224        # optional: pre-resized images, much faster loading
python scripts/inspect_batch.py --data storage/processed  # shapes + one decoded example per experiment
```

```python
from data import DriveLMDataset, compute_can_stats, load_processor, make_loader
from models import SpeedtrapVLM

size = (384, 224)                                   # W, H in multiples of 32: (W/32)*(H/32) = 84 tokens per image
proc, can_id = load_processor("Qwen/Qwen3.5-2B", size)
stats = compute_can_stats("storage/processed/train.jsonl")      # CAN normalization from the train split only
ds = DriveLMDataset("storage/processed/train.jsonl", "storage/drivelm/nuscenes/samples", proc,
                    experiment="image_can", can_stats=stats, image_size=size,
                    image_cache="storage/cache/384x224", can_token_id=can_id)
loader = make_loader(ds, batch_size=4, shuffle=True, num_workers=8)   # pads with data.Collator

vlm = SpeedtrapVLM.build(lora_r=16, can_inputs=ds.n_can_inputs, can_token_id=can_id)  # bf16, LoRA, CAN encoder
loss = vlm.loss(next(iter(loader)))                 # answer-only loss: same value as the model's own, far less memory
```

`SpeedtrapVLM.loss` uses `utils.answer_only_loss` rather than the model's own `model(**inputs).loss`. Qwen3.5's 248k-word vocabulary makes the model's own loss build float logits for every prompt and image token. That is about 2 GB per long sample, so 6 cameras at batch 4 overflows 16 GB. `answer_only_loss` computes logits only for answer tokens, in 256-token chunks.

Measured on an RTX 5070 Ti (16 GB) with `scripts/probe_memory.py`: Qwen3.5-2B in bf16, LoRA r=16 on the language model, gradient checkpointing, AdamW. Each batch is the longest records in a 3,000-record sample, so these are worst cases.

| Cameras, image size | Tokens (median / max) | Peak at batch 4 | Peak at batch 8 | Peak at batch 16 |
| --- | --- | --- | --- | --- |
| 6 × 384x224 | 594 / 1290 | 5.9 GiB | 7.4 GiB | 10.5 GiB |
| 6 × 448x256 | 762 / 1458 | 6.1 GiB | 7.8 GiB | 11.3 GiB |
| front × 640x352 | 271 / 967 | 5.5 GiB | 6.6 GiB | 8.9 GiB |

Step time grows in proportion to batch size (about 0.37 s per worst-case sample), so the GPU is already busy at batch 4. Larger batches add no speed; use batch 4–8 with gradient accumulation. On WSL, a run that needs more than the GPU's memory does not fail: it spills into shared system RAM and gets several times slower, so watch the step time, not just for out-of-memory errors.

Experiments (`data.EXPERIMENTS`): `image_only`, `image_can` (normalized CAN vector for a separate encoder, written at the `<|can_pad|>` placeholders), `can_text` (CAN as a sentence in the prompt), `can_only` (no images), `can_swapped` (another scene's CAN, fixed seed), and `image_can_hist`, `can_only_hist` and `can_text_hist`, which add the 3-second CAN history. With the encoder, history makes the CAN vector 22 numbers instead of 4: the current 4, then speed, acceleration and a valid flag (1 = recorded, 0 = missing) for each of the 6 steps. Labels cover only the answer and its `<|im_end|>`. Thinking is off, so the prompt ends with `<think>\n\n</think>\n\n`, as it does at generation time.

[← back to the README](../README.md)
