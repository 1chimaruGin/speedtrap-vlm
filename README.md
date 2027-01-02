<div align="center">

# speedtrap-vlm

**Teaching a 2B vision-language model to read the car's own CAN bus.**

[![CI](https://github.com/1chimaruGin/speedtrap-vlm/actions/workflows/ci.yml/badge.svg)](https://github.com/1chimaruGin/speedtrap-vlm/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-3d8bfd?style=flat-square)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3d8bfd?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Qwen3.5-2B](https://img.shields.io/badge/model-Qwen3.5--2B-3d8bfd?style=flat-square)](https://huggingface.co/Qwen/Qwen3.5-2B)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20weights-speedtrap--vlm-3d8bfd?style=flat-square)](https://huggingface.co/1chimaruGin/speedtrap-vlm)
[![W&B](https://img.shields.io/badge/tracked%20with-W%26B-3d8bfd?style=flat-square&logo=weightsandbiases&logoColor=white)](https://forge.coreweave.com/wandb/1chimarugin-lumina/speedtrap-vlm)
[![DVC](https://img.shields.io/badge/pipeline-DVC-3d8bfd?style=flat-square&logo=dvc&logoColor=white)](dvc.yaml)

[Results](#results) · [Demo](#demo) · [Method](#method) · [Quick start](#quick-start) · [Docs](#documentation)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/teaser_dark.png">
  <img src="assets/teaser.png" width="100%" alt="Three front camera views of a held-out nuScenes scene with its CAN reading, 26 km/h. Camera-only answer: going straight, driving slowly (wrong). Camera + CAN answer: slightly steering to the right, driving fast (right). Behavior answers exactly right on 388 held-out keyframes: 77% with CAN, 49% with the wrong CAN, 47% with cameras only.">
</picture>

</div>

A small learned encoder turns the vehicle's **speed, acceleration, yaw rate and steering angle** into 4 tokens in [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B)'s input, next to the camera images. Controlled ablations on [DriveLM-nuScenes](https://github.com/OpenDriveLab/DriveLM) measure what each input adds, and a second dataset, [comma2k19](https://github.com/commaai/comma2k19), tests it on highway driving with questions written from the car's own signals. Everything trains on one 16 GB consumer GPU.

<table>
<tr>
<td align="center" width="25%"><h3>+30 pts</h3>behavior accuracy<br>from the CAN bus</td>
<td align="center" width="25%"><h3>2.6×</h3>better object positions<br>from sharper images</td>
<td align="center" width="25%"><h3>92%</h3>"vehicle ahead?" right<br>from one camera (comma2k19)</td>
<td align="center" width="25%"><h3>43 M</h3>trainable parameters<br>7.6 GiB peak memory</td>
</tr>
</table>

## News

- **2027/01** comma2k19 through the same pipeline: 54,714 highway keyframes, questions about *now* and the *next 3 seconds*, three models trained and scored (camera only, camera + CAN, + CAN history). MLOps: CI, YAML configs, W&B, a DVC pipeline, model export and a Gradio demo.
- **2026/12** Headline model: `image_can` at 512×288 for 10 epochs (match F1 12.1 → 31.7). DriveLM-style scores, a CAN-history ablation, five input ablations and demos.

## Results

### The CAN bus is what the model needs for speed

Five models share data, schedule and seed, and differ **only in their input**. From single frames, cameras get the speed class right 55% of the time; with the real CAN signal, 83–86%. The control, **CAN from a different scene**, stays at the camera-only level, so the gain is the signal, not the extra parameters.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/behavior_accuracy_dark.png">
  <img src="assets/behavior_accuracy.png" width="100%" alt="Behavior accuracy on 388 held-out keyframes. Speed class: CAN only 86%, cameras + CAN encoder 83%, cameras + CAN as text 84%, cameras + wrong CAN 55%, cameras only 55%, majority 31%. Steering class: 90-91% with CAN, 83% without, majority 81%. Whole answer: 78%, 77%, 76%, 49%, 47%, majority 24%.">
</picture>

- **Encoder or text, a tie on accuracy** (77% vs 76%); the encoder uses 4 tokens instead of 44.
- **Each input has a job.** CAN alone is best on behavior but worst on everything else (val loss 0.365 vs 0.31): perception, prediction and planning need the cameras.

<details>
<summary><b>Ablation table and DriveLM-style scores</b></summary>

| Experiment | Input | Behavior exact | Speed | Steering | Val loss | DriveLM acc. | Match F1 |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `image_can` | 6 cameras + CAN encoder | **76.5%** | 82.7% | **91.0%** | **0.310** | **89.8%** | 12.1 |
| `can_text` | 6 cameras + CAN as a sentence | 75.8% | 84.3% | 90.2% | 0.314 | 89.7% | 12.9 |
| `can_only` | CAN encoder, no images | **77.6%** | **85.8%** | 90.7% | 0.365 | 89.6% | 2.2 |
| `image_only` | 6 cameras | 47.4% | 54.9% | 82.7% | 0.315 | 80.1% | **15.2** |
| `can_swapped` | 6 cameras + CAN from another scene | 48.7% | 55.2% | 83.0% | 0.316 | 80.2% | 14.0 |

384×224 images, 5 epochs × 57,504 questions, one seed each. Behavior: greedy decoding on all 388 held-out behavior questions (5 steering × 5 speed classes). DriveLM-style scores follow the challenge's own question selection on 2,807 questions ([how they are scored](docs/EVALUATION.md#drivelm-style-scores---category-drivelm)).

</details>

### Headline model: sharper images, then longer training

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/scale_up_dark.png">
  <img src="assets/scale_up.png" width="100%" alt="image_can scale-up. Object positions, match F1: 12.1 at 384x224 5 epochs, 23.7 at 512x288 5 epochs, 31.7 at 512x288 10 epochs. Behavior exact match: 76.5, 77.3, 74.0. Validation loss falls to its lowest near epoch 8 of the 10-epoch run.">
</picture>

| `image_can` | DriveLM acc. | Match F1 | Perception BLEU-4 · CIDEr | Planning BLEU-4 · CIDEr | Behavior exact |
| --- | :---: | :---: | :---: | :---: | :---: |
| 384×224, 5 epochs | **89.8%** | 12.1 | 0.591 · 0.202 | 0.582 · 3.64 | 76.5% |
| 512×288, 5 epochs | 89.6% | 23.7 | 0.585 · 0.208 | **0.584** · 3.66 | **77.3%** |
| **512×288, 10 epochs** | 89.0% | **31.7** | 0.581 · **0.237** | 0.579 · **3.67** | 74.0% |

DriveLM names objects by pixel position, and at 512×288 one image token covers about 100×100 original pixels instead of 130×130: match F1 doubles. Longer training improves positions and wording again; behavior dips by 13 of 388 questions.

### comma2k19: highway driving, questions from the car's own signals

[comma2k19](https://github.com/commaai/comma2k19) has no language labels, so [`data/build_comma2k19.py`](data/build_comma2k19.py) writes them from CAN, the fused pose and radar: what the car is doing **now**, whether a vehicle is ahead in its lane and how far, and what happens in the **next 3 seconds**. The model sees one front camera and the 4 CAN values, never the radar. One epoch over 47,944 keyframes takes 72 minutes.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/comma2k19_dark.png">
  <img src="assets/comma2k19.png" width="100%" alt="comma2k19 accuracy on 1,000 keyframes from 18 held-out drives for camera only, camera + CAN and + 3 s CAN history, against always giving the most common answer. Now: steering 85.6, 99.5, 99.4 (baseline 74.3); speed 83.8, 98.2, 99.0 (baseline 45.3); vehicle ahead 93.3, 92.1, 92.8 (baseline 67.3). Next 3 seconds: speed change 81.9, 87.4, 86.9 (baseline 70.5); turn 88.7, 90.2, 90.6 (baseline 73.2); gap to vehicle ahead 53.8, 56.8, 57.8 (baseline 54.5).">
</picture>

- **CAN carries the car's own motion.** Against the same model trained on the camera alone, CAN lifts steering from 86% to 99.5%, speed from 84% to 98%, and the next-3-seconds speed change from 82% to 87%: it catches 48 of 75 slow-downs, the camera alone 20.
- **The camera finds the car ahead, CAN or not:** 92–93% right on yes/no (most-common answer: 67%), its distance within 2.2–2.3 m on average, where always guessing 30 m is 21 m off.
- **Weak spots:** turns in the next 3 seconds barely move with CAN (89% → 90%), and whether the gap to the car ahead grows or shrinks stays near the most-common answer (54–58% vs 54.5%).
- **3 seconds of CAN history adds nothing**, here as on nuScenes. The CAN gains above hold up when whole drives are resampled (their 95% ranges exclude zero); every history difference's range includes it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/comma2k19_example_dark.png">
  <img src="assets/comma2k19_example.png" width="100%" alt="A comma2k19 front camera frame at 103 km/h behind a silver sedan, with the model's four answers: slightly steering to the left, driving very fast (right); yes, about 15 meters ahead (right); will keep its speed and turn slightly left (wrong, the reference is slow down and go straight); the gap will get larger (right).">
</picture>

<sub>Picked without looking at any answer: the first scored keyframe where the car slows down behind a vehicle.</sub>

<details>
<summary><b>Limitations (read before citing a number)</b></summary>

- **One seed per experiment.** Differences of a point or two are noise; the 30-point gaps are not.
- **DriveLM-style, not leaderboard numbers.** Accuracy is exact match on free text (not 4-way multiple choice), text is tokenized with a regex, and the GPT score is not computed. They compare fairly between our runs only.
- **No separate test split.** The headline setup (512×288, 10 epochs) was chosen on the same held-out scenes it is scored on: two choices, not a sweep, but slightly optimistic.
- **Behavior describes the car's own motion,** which the CAN bus measures, so a large gain is expected. The point is how cleanly a VLM learns a new non-text input, and the control that shows it fails with mismatched CAN.
- **nuScenes speed labels are relative to city traffic and overlap:** "driving fast" has a median of 26 km/h. They seem to describe the next few seconds, which is likely why even the CAN models stop at 83–86% speed accuracy, with every miss one class off.
- **comma2k19 answers are written by rules** from the signals (thresholds in [DATA.md](docs/DATA.md#5-comma2k19-highway-driving-questions-from-the-signals)), one epoch, one seed. "Now" questions follow directly from the CAN input, so the 98–99.5% there is expected; the "next" questions and the vehicle ahead are the real test.

</details>

## Demo

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/drive_dark.gif">
  <img src="assets/drive.gif" width="100%" alt="Animation through the 7 keyframes of held-out scene-0026: front cameras, the CAN speed curve as the car speeds up to 25 km/h and slows to 13 km/h, and both models' answers. Camera + CAN: 7 of 7 right. Cameras only: 2 of 7.">
</picture>

A held-out scene, keyframe by keyframe: camera + CAN **7 of 7** right, cameras only **2 of 7**. Hand-picked as the scene where CAN helps most (`scripts/make_gif.py --pick best`; `--pick rule` chooses one without looking at answers).

<details>
<summary><b>Scene understanding: objects, prediction, planning</b></summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/scene_demo_dark.jpg">
  <img src="assets/scene_demo.jpg" width="100%" alt="Six camera views of held-out scene-0440 with reference objects (white rings) and the objects the model named (blue diamonds), followed by six questions with the reference and the model's answer. Four of six are word-for-word right.">
</picture>

The headline model on a rainy street it never saw. It finds 3 of 6 important objects and writes their pixel positions close to the reference; the keyframe was picked by a rule (most important objects), not by the answers.

</details>

<details>
<summary><b>Every ablation model on one keyframe</b></summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/demo_1_dark.jpg">
  <img src="assets/demo_1.jpg" width="100%" alt="Six camera views of held-out scene-0419, the CAN reading, and every experiment's answer to the behavior question">
</picture>

Chosen as a keyframe where the camera + CAN models are right and the camera-only model gets the speed wrong (`scripts/make_demo.py`); here the CAN-only model misses it too.

</details>

**Try it.** The trained weights are on the Hugging Face Hub as [`1chimaruGin/speedtrap-vlm`](https://huggingface.co/1chimaruGin/speedtrap-vlm) (43 M parameters, with 3 held-out example scenes); the base model downloads on its own:

```bash
python app.py --model 1chimaruGin/speedtrap-vlm      # Gradio demo: 6 cameras + CAN sliders
python inference.py --run storage/runs/image_can_512_10ep --keyframe 4c2502cbaa1449af895d4f0ede163f29   # your own run
```

## Method

```mermaid
flowchart LR
    cams["📷 cameras"] --> vit["vision encoder<br/>(frozen)"] --> proj["projector<br/>(trained)"]
    can["🚗 CAN bus<br/>speed · accel · yaw rate · steering"] --> enc["CAN encoder MLP<br/>→ 4 tokens (trained)"]
    q["❓ question"] --> tok["tokenizer"]
    proj --> lm["Qwen3.5-2B<br/>+ LoRA r=16"]
    enc --> lm
    tok --> lm
    lm --> ans["💬 answer"]
```

| | |
| --- | --- |
| **CAN injection** | 4 `<\|can_pad\|>` placeholders; a forward hook writes the encoder's vectors over their embeddings, so image placement and Qwen's 3D position ids keep working. |
| **Answer-only chunked loss** | Logits for answer tokens only, 256 at a time, instead of ~2 GB per sample over a 248k vocabulary. |
| **Question packing** | Up to 8 questions of one keyframe per sample: images encoded once, 4.5× more questions per second. |
| **Balanced sampling** | ≤ 16 questions per keyframe per epoch, resampled every epoch: 34 minutes per epoch instead of 15.5 hours. |
| **Pause and resume** | A signal checkpoints and exits; resuming replays the exact data order. A background queue runs experiments. |

## Quick start

```bash
git clone https://github.com/1chimaruGin/speedtrap-vlm.git && cd speedtrap-vlm
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-data.txt -r requirements-train.txt

# Data: DriveLM (free Hugging Face login) + nuScenes CAN bus (free account)
python scripts/prepare_data.py --nuscenes-archives ~/Downloads
python data/build_dataset.py && python scripts/cache_images.py --size 512x288

# Train in the background (pause any time), then score
python scripts/train_queue.py start configs/scale_up/image_can_512_10ep.yaml
python eval.py --run storage/runs/image_can_512_10ep --category drivelm

# comma2k19 (MIT): build the questions, train, score
python data/build_comma2k19.py --raw /path/to/comma2k19 --extract
python scripts/train_queue.py start configs/comma2k19/image_can.yaml
python eval.py --run storage/runs/comma2k19_image_can_1ep --category comma2k19
```

Every run is a YAML file in [`configs/`](configs/). Add `--wandb` to log to Weights & Biases; `dvc repro <stage>` rebuilds any result from [`dvc.yaml`](dvc.yaml); CI runs ruff and 100 CPU tests on every push.

## Documentation

| | |
| --- | --- |
| [Data](docs/DATA.md) | Download, the DriveLM converter, CAN alignment, the comma2k19 question builder, the dataset class |
| [Training](docs/TRAINING.md) | What is trained, sampling, packing, configs, pause and resume, the queue, W&B and DVC |
| [Evaluation](docs/EVALUATION.md) | Scoring (behavior, DriveLM-style, comma2k19), inference, figures, model export and the Gradio demo |

<details>
<summary><b>Repository layout</b></summary>

```text
data/       DriveLM converter, comma2k19 question builder, dataset, CAN helpers
models/     vision encoder · language model (LoRA) · CAN encoder + injector · SpeedtrapVLM
utils/      answer-only loss · scorers (behavior, DriveLM-style, comma2k19) · W&B tracking
configs/    one YAML per reported run
scripts/    download · image cache · training queue · export · figures · demos
train.py    Trainer      eval.py    Evaluator      inference.py    Predictor / Runner      app.py    Gradio demo
```

</details>

## License

Code: [MIT](LICENSE). This repository contains no dataset files; the weights are [on the Hub](https://huggingface.co/1chimaruGin/speedtrap-vlm) under CC BY-NC-SA 4.0. [DriveLM](https://github.com/OpenDriveLab/DriveLM) and [nuScenes](https://www.nuscenes.org/) (including the CAN bus expansion) are **CC BY-NC-SA 4.0**, non-commercial; the nuScenes images in `assets/` are © Motional, used under that license, and adapters trained on them inherit its terms. [comma2k19](https://github.com/commaai/comma2k19) is MIT (comma.ai). [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) is Apache 2.0.

Built on [DriveLM](https://github.com/OpenDriveLab/DriveLM), [nuScenes](https://www.nuscenes.org/), [comma2k19](https://github.com/commaai/comma2k19), [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-2B), 🤗 [Transformers](https://github.com/huggingface/transformers), [PEFT](https://github.com/huggingface/peft) and [flash-linear-attention](https://github.com/fla-org/flash-linear-attention). If you build on this work, please cite DriveLM and nuScenes as well.

```bibtex
@misc{speedtrapvlm2026,
  title        = {speedtrap-vlm: Teaching a Vision-Language Model to Read the Car's CAN Bus},
  author       = {Kyi Thar Hein},
  year         = {2026},
  howpublished = {\url{https://github.com/1chimaruGin/speedtrap-vlm}}
}
```
