<div align="center">

# 🚗 speedtrap-vlm

### Teaching a 2B vision-language model to read the car's own speedometer

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.11](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers 5.27](https://img.shields.io/badge/🤗%20Transformers-5.27-FFD21E)](https://github.com/huggingface/transformers)
[![Model: Qwen3.5-2B](https://img.shields.io/badge/Model-Qwen3.5--2B-7B61FF)](https://huggingface.co/Qwen/Qwen3.5-2B)
[![Data: DriveLM-nuScenes](https://img.shields.io/badge/Data-DriveLM--nuScenes-0072B2)](https://github.com/OpenDriveLab/DriveLM)
[![GPU: 1× 16 GB](https://img.shields.io/badge/GPU-1×%2016%20GB-76B900?logo=nvidia&logoColor=white)](#-results)

[\[🚀 Quick Start\]](#-quick-start)
[\[📊 Results\]](#-results)
[\[🎬 Demo\]](#-demo)
[\[🧠 Method\]](#-method)
[\[📖 Docs\]](#-documentation)
[\[📝 Citation\]](#-citation)

<img src="assets/teaser.png" width="95%" alt="Three front camera views of a held-out scene with its CAN reading (26 km/h). The camera-only model answers 'going straight, driving slowly'; the camera + CAN model answers correctly 'slightly steering to the right, driving fast'. Bar chart: exact-match accuracy 47% cameras only, 49% with wrong CAN, 77% with CAN.">

</div>

**speedtrap-vlm** fine-tunes [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) to answer driving questions about [DriveLM-nuScenes](https://github.com/OpenDriveLab/DriveLM) scenes. The model sees all six cameras **and** the vehicle's own **CAN bus**: speed, acceleration, yaw rate and steering angle. A small learned encoder turns the CAN signals into 4 tokens in the language model's input. Seven controlled experiments isolate what each input contributes, and a scale-up of the best one to sharper images and longer training gives the headline model. Everything trains on a single 16 GB consumer GPU.

## 📰 News

- `2026/12/23`: 🏆 New headline model: `image_can` at 512×288 for 10 epochs. DriveLM match F1 goes from 12.1 to 31.7. Also new: DriveLM-style scores on 2,807 held-out questions (`eval.py --category drivelm`), a CAN-history ablation (no gain), and class-based code (`SpeedtrapVLM`, `Trainer`, `Evaluator`).
- `2026/12/20`: 🔥 Released five 5-epoch input ablations, behavior-accuracy evaluation (`eval.py`), inference (`inference.py`), demos for speed and steering and for scene understanding, and an animated drive through a held-out scene.
- `2026/12/19`: ⚡ The CAN encoder now writes 4 tokens, initialized at the scale of the model's own token embeddings. Training questions are resampled every epoch, and training can be paused and resumed exactly, with a background experiment queue.

## ✨ Highlights

- 🏆 **2.6× better object positions.** Sharper images (512×288 instead of 384×224) and twice the training take DriveLM match F1 from **12.1 → 31.7** and perception CIDEr from 0.202 → 0.237. DriveLM accuracy stays at 89%.
- 🎯 **+30 points from the CAN bus.** On 388 held-out behavior questions, exact-match accuracy goes from **47% → 77%**, and speed-class accuracy from **55% → 83%**.
- 🧪 **A control that rules out "more parameters".** The same model fed CAN from a *different* scene stays at 49%. The gain comes from the signal itself.
- 🔌 **Two ways to inject a new input, compared.** A learned 4-token encoder ties with writing the numbers into the prompt as text (77% vs 76%) and uses 11× fewer tokens.
- 📉 **An honest negative result.** Giving the model the last 3 seconds of speed and acceleration does not help, with cameras (75.8% vs 76.5%) or without (76.8% vs 77.6%).
- 🪶 **Small and cheap.** 43M trainable parameters (1.9% of the model: LoRA r=16, vision projector, CAN encoder). Peak memory is 7.6 GiB. On an RTX 5070 Ti, each 5-epoch ablation takes about 3 hours, and the 10-epoch headline model 8 hours.
- 🛠️ **Built for one GPU:**
  - A chunked answer-only loss avoids 2 GB of logits per sample.
  - Multi-question packing gives 4.5× more questions per second.
  - Balanced per-epoch sampling cuts an epoch from 15.5 h to 34 min.
  - Training pauses and resumes exactly, so the GPU can be freed at any time.

## 📊 Results

### 🏆 Headline model

The best input setup, `image_can` (6 cameras + CAN encoder), scaled up in two steps: sharper images, then twice the training. Scores are on the 388 held-out keyframes, with DriveLM's own question selection: 2,807 questions in all ([how it is scored](docs/EVALUATION.md#drivelm-style-scores---category-drivelm)).

| `image_can` | DriveLM<br>accuracy | Match F1<br>(object positions) | Perception<br>BLEU-4 · ROUGE-L · CIDEr | Planning<br>BLEU-4 · CIDEr | Behavior<br>exact match | Val loss |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| 384×224, 5 epochs | **89.8%** | 12.1 | 0.591 · 0.682 · 0.202 | 0.582 · 3.64 | 76.5% | 0.310 |
| 512×288, 5 epochs | 89.6% | 23.7 | 0.585 · 0.683 · 0.208 | 0.584 · 3.66 | **77.3%** | **0.296** |
| **512×288, 10 epochs** ⭐ | 89.0% | **31.7** | 0.581 · 0.682 · **0.237** | 0.579 · **3.67** | 74.0% | 0.298 |

<sub>**DriveLM accuracy:** exact match on 1,134 behavior, moving-status and yes/no questions. **Match F1:** in 121 answers that list objects with their pixel positions, F1 between the predicted and reference points, where a point counts as found within 16 px. **Perception:** 388 answers listing the important objects. **Planning:** 1,164 planning answers, scored with language metrics because DriveLM's GPT judge is not run. CIDEr on planning answers is much higher than on perception, likely because planning answers are short, template-like sentences.</sub>

<p align="center"><img src="assets/scale_up.png" width="95%" alt="Three panels. Match F1: 12.1 at 384x224 for 5 epochs, 23.7 at 512x288 for 5 epochs, 31.7 at 512x288 for 10 epochs. Behavior exact match: 76.5%, 77.3%, 74.0%. Validation loss over epochs: the 10-epoch run reaches its lowest value near epoch 8 and rises slightly after."></p>

- 🔍 **Resolution is what object positions need.** DriveLM names objects by their pixel position in a 1600×900 camera image. At 384×224, one image token covers about 130×130 original pixels; at 512×288, about 100×100. Match F1 doubles, and nothing else changes beyond noise.
- ⏱️ **Longer training helps object positions and wording again** (match F1 23.7 → 31.7, CIDEr 0.208 → 0.237), but not the rest. Validation loss bottoms out near epoch 8, and behavior accuracy drops by 3.3 points (13 of 388 questions, about one standard error). The 10-epoch model is the headline for scene understanding. For speed and steering alone, the 5-epoch 512×288 model is as good or better.

### 🧪 Input ablation

All five experiments share the data, schedule, seed and hyperparameters (5 epochs × 57,504 questions, LoRA r=16). They differ **only in what the model is given**:

| Experiment | Model input | Behavior<br>exact match | Speed<br>class | Steering<br>class | Val loss<br>(all questions) |
| --- | --- | :---: | :---: | :---: | :---: |
| `image_can` ⭐ | 6 cameras + CAN encoder (4 tokens) | **76.5%** | 82.7% | **91.0%** | **0.310** |
| `can_text` | 6 cameras + CAN written as a sentence | 75.8% | 84.3% | 90.2% | 0.314 |
| `can_only` | CAN encoder only, no images | **77.6%** | **85.8%** | 90.7% | 0.365 |
| `image_only` | 6 cameras | 47.4% | 54.9% | 82.7% | 0.315 |
| `can_swapped` | 6 cameras + CAN from another scene *(control)* | 48.7% | 55.2% | 83.0% | 0.316 |
| *majority guess* | | *24.0%* | *31.2%* | *81.2%* | |

<sub>**Behavior metrics:** greedy decoding on all 388 behavior questions of held-out scenes. Each answer is one of 5 steering × 5 speed classes. **Val loss:** a fixed 400-question subset of the same held-out scenes, mostly perception, prediction and planning questions. All runs here use 384×224 images.</sub>

<p align="center"><img src="assets/behavior_accuracy.png" width="95%" alt="Behavior accuracy per experiment: speed, steering and exact match, against a majority-guess baseline"></p>

**What the ablation shows:**

1. 📷 **Cameras alone cannot judge speed.** From single frames, the speed class is right 55% of the time; with CAN, 83–86%. With the CAN encoder, every speed miss is off by just one class.
2. 🔍 **The model reads the CAN values.** `can_swapped` has the same encoder, tokens and parameters, but CAN from an unrelated scene. It does no better than camera-only.
3. 🧩 **Each input has a job.** CAN alone is best on behavior, but clearly the worst on everything else (val loss 0.365 vs 0.31). Perception, prediction and planning questions need the cameras. `image_can` is the best model overall.
4. ⚖️ **Encoder vs text is a tie on accuracy.** The encoder wins on efficiency: 4 tokens instead of 44, and a fixed input size.

<p align="center"><img src="assets/val_loss.png" width="70%" alt="Validation loss over 5 epochs for the five experiments"></p>

Validation loss is still falling, or flat, at epoch 5 in every run; there is no sign of overfitting.

<details>
<summary><b>DriveLM-style scores for the ablation</b></summary>

| Experiment | DriveLM<br>accuracy | Match F1 | Perception<br>BLEU-4 · CIDEr | Planning<br>BLEU-4 · CIDEr |
| --- | :---: | :---: | :---: | :---: |
| `image_can` | 89.8% | 12.1 | 0.591 · 0.202 | 0.582 · 3.64 |
| `can_text` | 89.7% | 12.9 | 0.591 · 0.213 | 0.583 · 3.64 |
| `can_only` | 89.6% | 2.2 | 0.465 · 0.034 | 0.578 · 3.59 |
| `image_only` | 80.1% | 15.2 | 0.587 · 0.203 | 0.575 · 3.58 |
| `can_swapped` | 80.2% | 14.0 | 0.593 · 0.215 | 0.573 · 3.55 |

The accuracy gap is the behavior questions again: moving-status and yes/no questions are 92–99% right for every run. Without cameras (`can_only`), the model cannot place objects (match F1 2.2) or describe them (CIDEr 0.034). With cameras, perception and planning text scores are the same with or without CAN. At 384×224, match F1 differences of a few points are noise (121 questions).

</details>

### 📉 CAN history: no gain

The `*_hist` experiments add the last 3 seconds of CAN to the encoder input: speed and acceleration every 0.5 s, 22 inputs instead of 4. Everything else is the same as the ablation (384×224, 5 epochs).

| Experiment | Behavior<br>exact match | Speed<br>class | Steering<br>class | Val loss |
| --- | :---: | :---: | :---: | :---: |
| `image_can` | 76.5% | 82.7% | 91.0% | 0.310 |
| `image_can_hist` | 75.8% | 83.2% | 91.0% | 0.312 |
| `can_only` | 77.6% | 85.8% | 90.7% | 0.365 |
| `can_only_hist` | 76.8% | 83.2% | 92.3% | 0.366 |

Every difference is within noise. The speed labels seem to describe what the car is about to do (see the limitations below), and the past 3 seconds do not reveal that.

<details>
<summary><b>⚠️ Limitations (read before citing a number)</b></summary>

- **One seed per experiment.** Runs on a GPU are not bit-reproducible, and differences of a point or two, such as 76.5% vs 77.6%, are within noise. The 30-point gaps are not.
- **Steering is easy to guess.** 81% of held-out keyframes are "going straight", so steering accuracy has little room above the majority guess.
- **DriveLM-style, not leaderboard numbers.** The scores follow DriveLM's challenge rules for picking and scoring questions, with three differences: accuracy is exact match on free text instead of 4-way multiple choice, text is tokenized with a regex instead of the Java PTB tokenizer, and the GPT score is not computed. They compare fairly between our runs, not with the leaderboard. Details are in [Evaluation](docs/EVALUATION.md#drivelm-style-scores---category-drivelm).
- **No separate test split.** The headline setup (512×288, 10 epochs) was chosen by looking at the same held-out scenes it is scored on. That is two choices, not a tuning sweep, but the numbers are slightly optimistic for it.
- **Behavior describes the vehicle's own motion,** which the CAN bus measures directly, so a large gain there is expected. The point of the study is how cleanly a VLM learns to use a new non-text input, and the control showing it fails with mismatched CAN.
- **Speed classes are relative to city driving, and they overlap.** nuScenes is slow urban traffic in Boston and Singapore. "Driving fast" has a median of 26 km/h in our training keyframes, and "very fast" a median of 36 km/h. The classes are not simple speed cutoffs either: "driving slowly" reaches up to 33 km/h, and some "not moving" keyframes are at up to 22 km/h. The label most likely describes the next few seconds of driving, such as braking to a stop, which one CAN reading cannot fully show. That probably explains why even the CAN models stop at 83–86% speed accuracy, with every miss one class off. Adding the last 3 seconds of CAN did not change this ([CAN history](#-can-history-no-gain)).

  | DriveLM speed label | not moving | slowly | normal speed | fast | very fast |
  | --- | :---: | :---: | :---: | :---: | :---: |
  | Median speed (middle 80%), km/h | 0 (0–4) | 11 (2.5–17) | 18.5 (13–23) | 26 (20–31) | 36 (31–46) |

</details>

## 🎬 Demo

### Scene understanding: objects, prediction, planning

The headline model (`image_can`, 512×288, 10 epochs) answered perception, prediction and planning questions about a rainy street it never saw in training. DriveLM refers to objects by their pixel position in one camera, and the model answers the same way, so we can draw where it "looks". **White circles** mark the reference objects; **blue diamonds** mark the objects the model named, at the positions it wrote.

<p align="center"><img src="assets/scene_demo.png" width="95%" alt="Six camera views of held-out scene-0440 with reference objects (white circles) and the objects the model named (blue diamonds), followed by six questions with reference and model answers"></p>

- **5 of 6 answers are word-for-word right.** On the hardest question, which asks the model to list the important objects, it finds 3 of the 6 and writes their positions close to the reference: the red car at (1525, 555) against (1537, 555), and the black SUV and the white pickup within about 55 px. The 5-epoch 384×224 model was off by 85–110 px on those two. It calls the pickup a "white truck", misses three vehicles, and adds a truck behind the ego vehicle that the reference does not list. The model numbers its objects in its own order, so its c1 is not the reference's c1.
- **How the keyframe was chosen.** `scripts/make_scene_demo.py` picks it without looking at any answer: the held-out keyframe with the most important objects, ties broken by how many are in the front cameras. These free-text categories have no accuracy score yet (see [limitations](#-results)), so read this as an example, not a measurement.

### Speed and steering: every experiment side by side

Every ablation experiment (384×224, 5 epochs) answered *"Predict the behavior of the ego vehicle."* on a scene it never saw in training. Wrong answers are shown in color.

<p align="center"><img src="assets/demo_1.png" width="95%" alt="Six camera views of held-out scene-0419, the CAN reading, and every experiment's answer"></p>

<details>
<summary><b>One more example, and how these keyframes were chosen</b></summary>

<p align="center"><img src="assets/demo_2.png" width="95%" alt="Six camera views of held-out scene-0539, the CAN reading, and every experiment's answer"></p>

These keyframes were **chosen** as cases where both CAN models are right and the camera-only model gets the speed wrong; `scripts/make_demo.py` picks them from the evaluation output. The [results](#-results) above are over all 388 held-out keyframes.

</details>

### Driving through a scene

<p align="center"><img src="assets/drive.gif" width="85%" alt="Animation through the 7 keyframes of held-out scene-0026: the front cameras, the CAN speed curve with a moving marker as the car speeds up to 25 km/h and slows to 13 km/h, and the camera-only and camera + CAN answers with running scores: camera + CAN 7 of 7, camera-only 2 of 7"></p>

This steps through all 7 keyframes of held-out scene-0026 over 15 seconds. The speed curve is the real CAN data between keyframes; DriveLM only has images at the keyframes, so this is a slideshow, not a video. Camera + CAN gets **7 of 7** right and camera-only **2 of 7**. In the last frame, the car is doing 13 km/h and the camera-only model thinks it is not moving.

**This scene is hand-picked:** it is the held-out scene where CAN helps most, among scenes whose speed changes by at least 10 km/h (`python scripts/make_gif.py --pick best`). For a scene picked without looking at results, run `--pick rule`. It chooses scene-0746, a hard scene where the car brakes to a stop and camera + CAN gets only 4 of 8, because the labels already describe the coming stop. The [results](#-results) table has the full averages.

**Try it.** Any keyframe id from `val.jsonl` works:

```console
$ python inference.py --run storage/runs/image_can_512_10ep --keyframe 4c2502cbaa1449af895d4f0ede163f29
question:  Predict the behavior of the ego vehicle.
model:     The ego vehicle is slightly steering to the right. The ego vehicle is driving fast.
reference: The ego vehicle is slightly steering to the right. The ego vehicle is driving fast.

$ python inference.py --run storage/runs/image_can_512_10ep --keyframe 4c2502cbaa1449af895d4f0ede163f29 \
      --question "What are objects to the front of the ego car?"
model:     There are many barriers, one truck, and one car in front of the ego car.
```

## 🧠 Method

```mermaid
flowchart LR
    cams["📷 6 cameras<br/>512×288 each"] --> vit["vision encoder<br/>(frozen)"]
    vit --> proj["vision projector<br/>(trained)"]
    can["🚗 CAN bus<br/>speed · accel · yaw rate · steering"] --> norm["normalize<br/>(train-split stats)"]
    norm --> enc["CAN encoder MLP<br/>→ 4 tokens (trained)"]
    q["❓ question"] --> tok["tokenizer"]
    proj --> lm["Qwen3.5-2B language model<br/>+ LoRA r=16 (trained)"]
    enc --> lm
    tok --> lm
    lm --> ans["💬 answer"]
```

| Component | What it does | Why |
| --- | --- | --- |
| **Scene-level split** | 10% of scenes held out (334,518 train / 35,269 val questions) | Every number above is on scenes the model never saw in training. |
| **CAN injection** | 4 `<\|can_pad\|>` placeholder tokens; a forward hook on the embedding layer writes the encoder's 4 vectors over them | The model still gets plain `input_ids`, so image placement and Qwen's 3D position ids keep working. |
| **Image size** | 512×288 per camera, 144 tokens each (384×224 and 84 tokens in the ablation) | The same 16:9 shape as the original 1600×900 images; object positions need the extra detail. |
| **Encoder init** | Output starts at the RMS of real token embeddings (≈ 0.015) | Too small and the model ignores CAN; too large and it swamps the prompt. |
| **Answer-only chunked loss** | Logits only for answer tokens, 256 at a time | Qwen3.5's 248k vocabulary would otherwise allocate about 2 GB of logits per sample. |
| **Question packing** | Up to 8 questions of one keyframe form one multi-turn sample | The six images are encoded once per 8 questions: 6 → 28 questions per second. |
| **Balanced sampling** | ≤ 16 questions per keyframe per epoch, even across categories, new ones each epoch | 34 min per epoch instead of about 15.5 h; 5 epochs still cover 77% of all questions. |
| **Pause and resume** | A signal saves a checkpoint and exits; resuming replays the exact data order | Long runs share the GPU with everything else, and a background queue runs the experiments. |

## 🚀 Quick Start

```bash
git clone https://github.com/1chimaruGin/speedtrap-vlm.git && cd speedtrap-vlm

# 1. Install (pick the torch build for your CUDA version)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-data.txt -r requirements-train.txt

# 2. Data: DriveLM (gated, free Hugging Face login) + nuScenes CAN bus (free account)
python scripts/prepare_data.py --nuscenes-archives ~/Downloads
python data/build_dataset.py                       # -> storage/processed/{train,val}.jsonl
python scripts/cache_images.py --size 512x288      # optional: much faster loading

# 3. Train the headline model in the background (about 8 h; pause any time to free the GPU)
python scripts/train_queue.py start image_can --suffix _512_10ep -- \
    --image-size 512x288 --epochs 10 --eval-every 449 --save-every 225
python scripts/train_queue.py status               # or: pause / start
#    The ablation: cache 384x224 images, then
#    train_queue.py start image_can image_only can_text can_swapped can_only --suffix _5ep -- --epochs 5 ...

# 4. Evaluate and ask questions
python eval.py --run storage/runs/image_can_512_10ep                     # behavior questions
python eval.py --run storage/runs/image_can_512_10ep --category drivelm  # DriveLM-style scores
python inference.py --run storage/runs/image_can_512_10ep --keyframe <keyframe id from val.jsonl>
```

## 📖 Documentation

| Guide | Contents |
| --- | --- |
| 📦 [Data](docs/DATA.md) | Accounts, download, the converter, CAN alignment, the PyTorch dataset, and memory measurements per image size |
| 🏋️ [Training](docs/TRAINING.md) | What is trained, question sampling, packing, checkpoints, pause and resume, the experiment queue, epoch timings |
| 📏 [Evaluation](docs/EVALUATION.md) | `eval.py` scoring, `inference.py`, and how to regenerate every figure in this README |

## 📁 Repository layout

```text
speedtrap-vlm/
├── data/            converter (build_dataset.py), DriveLMDataset, CAN helpers, collator
├── models/          VisionEncoder · LanguageModel (LoRA) · CanEncoder + CanInjector · SpeedtrapVLM (puts them together)
├── utils/           answer-only chunked loss · BehaviorScorer · DriveLMScorer
├── scripts/         download · image cache · memory probe · experiment queue · demo · figures
├── docs/            detailed guides
├── assets/          README figures (scripts/make_figures.py)
├── train.py         Trainer: data, model, optimizer, checkpoints, pause and resume
├── eval.py          Evaluator: generate answers on held-out scenes and score them
├── inference.py     Runner: answer questions about one keyframe
└── storage/         data, caches, runs (gitignored)
```

## 🔭 Roadmap

- [x] Five-way input ablation (cameras / CAN / both / text / control)
- [x] Behavior accuracy on all held-out keyframes
- [x] Pause/resume training and a background experiment queue
- [x] DriveLM-style metrics: accuracy, match F1, BLEU, ROUGE-L, CIDEr
- [x] A short CAN history (no gain)
- [x] Higher image resolution and longer training (match F1 12.1 → 31.7)
- [ ] DriveLM's GPT score for planning answers
- [ ] Several seeds per experiment, with confidence intervals
- [ ] LoRA adapters on the Hugging Face Hub, plus an interactive demo

## 📜 License

- **Code:** [MIT](LICENSE).
- **Data:** this repository contains no dataset files and no trained weights.
  - [DriveLM](https://github.com/OpenDriveLab/DriveLM) and [nuScenes](https://www.nuscenes.org/), including its CAN bus expansion, are **CC BY-NC-SA 4.0**, for non-commercial use only. Download them yourself under their terms.
  - The camera images in `assets/` are from nuScenes (© Motional), used under that license.
- **Model:** [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) is Apache 2.0. Adapters trained on the data above fall under its non-commercial terms.

## 🙏 Acknowledgements

This project builds on [DriveLM](https://github.com/OpenDriveLab/DriveLM) (OpenDriveLab), [nuScenes](https://www.nuscenes.org/) (Motional), [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-2B) (Qwen team), 🤗 [Transformers](https://github.com/huggingface/transformers) and [PEFT](https://github.com/huggingface/peft), and [flash-linear-attention](https://github.com/fla-org/flash-linear-attention). If you build on this work, please cite [DriveLM](https://github.com/OpenDriveLab/DriveLM#citation) and [nuScenes](https://www.nuscenes.org/nuscenes) as well.

## 📝 Citation

```bibtex
@misc{speedtrapvlm2026,
  title        = {speedtrap-vlm: Teaching a Vision-Language Model to Read the Car's CAN Bus},
  author       = {Kyi Thar Hein},
  year         = {2026},
  howpublished = {\url{https://github.com/1chimaruGin/speedtrap-vlm}}
}
```

<div align="center">

If you found this interesting, a ⭐ helps others find it.

</div>
