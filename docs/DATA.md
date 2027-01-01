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

## 5. comma2k19: highway driving, questions from the signals

[comma2k19](https://github.com/commaai/comma2k19) (MIT, comma.ai) is 33 hours of California highway commuting: 2,035 one-minute segments from 178 drives, by a Toyota RAV4 (`Chunk_1`–`2`) and a Honda Civic (`Chunk_3`–`10`), about 100 GB. Each segment has the front camera (1164×874, 20 fps), CAN bus (speed, steering angle, radar tracks), an IMU, GNSS and a fused pose for every frame, all on one clock. It has no language labels, so `data/build_comma2k19.py` writes questions from the signals, in the same JSONL format as DriveLM-nuScenes:

```bash
python data/build_comma2k19.py --raw /path/to/comma2k19 --limit 20         # 20 segments, labels only, to look at
python data/build_comma2k19.py --raw /path/to/comma2k19 --extract --workers 8   # everything (~3 min labels, ~20 min images)
```

One keyframe every 2 s, with at least 3 s of signals on both sides: 54,714 keyframes (47,944 train, 6,770 val) and 196,000 questions. Each keyframe gets up to four questions:

| Category | Question | Answer, from |
| --- | --- | --- |
| behavior (now) | What is the ego vehicle doing now? | DriveLM's form, "The ego vehicle is going straight. The ego vehicle is driving fast.", from yaw rate and speed |
| perception (now) | Is there a vehicle ahead of the ego vehicle in its lane? | "Yes, about 35 meters ahead." / "No.", from radar |
| prediction (next) | What will the ego vehicle do in the next 3 seconds? | "The ego vehicle will slow down and go straight.", from the speed and heading change |
| prediction (next) | How will the distance to the vehicle ahead change in the next 3 seconds? | smaller / about the same / larger, from the same radar track 3 s later |

- **The model never sees radar.** The vehicle-ahead questions must be answered from the camera, and the "next" questions test whether the CAN input and its 3 s history help predict what happens next.
- **Same CAN input as nuScenes:** speed (km/h), acceleration (m/s², from the change in CAN speed), yaw rate (rad/s, from the fused pose) and steering wheel angle (rad), all left positive, plus the same 3 s history. The model and `data/dataset.py` work unchanged.
- **Absolute speed classes for highways:** not moving below 1 km/h, slowly below 30, normal speed below 60, fast below 100, and very fast above that. nuScenes' classes are relative to slow city traffic.
- **The vehicle ahead** is the nearest radar track in the ego lane (±1.8 m, the lane bent by the current turn), within 80 m. Tracks that are not moving count only when closer than 30 m or when the ego vehicle is nearly stopped: far stationary returns are mostly signs and bridges.
- **Split by drive:** 10% of each car's drives are validation, fixed by the seed, so no drive has keyframes in both splits.
- **Yaw from the pose, not the gyro.** The logged gyro is corrected by an online bias estimate that is off by up to 0.06 rad/s in some Civic drives: parked cars read as turning, and gentle curves leaned left 2:1. The heading of `global_pose/frame_orientations` has no such drift: it reads 0 when stopped and follows steering × speed (correlation 0.91–1.00). With it, left and right turns are balanced (7,173 vs 7,133 slight steering).
- Images are stored at 640×480 (about 25 KB each, 1.3 GB in all); the dataset resizes them to the training size. At 512×384, a sample is about 360 tokens. Only the raw `Chunk_*` folders are read.

Training and scoring use the same scripts as nuScenes, with the configs in `configs/comma2k19/`:

```bash
python train.py --config configs/comma2k19/image_can.yaml        # also image_can_hist.yaml, image_only.yaml
python eval.py --run storage/runs/comma2k19_image_can_1ep --category comma2k19
```

One epoch is 47,944 samples (one per keyframe, holding all its questions), 5,993 steps of 8. `--category comma2k19` (`utils.Comma2k19Scorer`) answers the questions of 1,000 keyframes spread over all 18 val drives (3,628 questions; `--keyframes 0` for all) and scores each question kind by the parts of its answer: steering and speed class (behavior), yes/no and distance error (vehicle ahead), speed change and turn (next 3 s), and the gap class. The classes are unbalanced: on those 1,000 keyframes, always answering "keep its speed" is right 70% of the time, "go straight" 73%, "a vehicle ahead" 67% and "the gap stays about the same" 55%. So every part also reports this majority baseline and the macro recall (the mean per-class recall; the majority baseline scores 1 / number of classes on it).

[← back to the README](../README.md)
