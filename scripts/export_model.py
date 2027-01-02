#!/usr/bin/env python3
"""Export a trained run as a small, self-describing model folder, ready for the Hugging Face Hub.

    python scripts/export_model.py                                   # headline run -> storage/export/speedtrap-vlm
    python scripts/export_model.py --run storage/runs/image_can_5ep --out storage/export/image_can_5ep
    python scripts/export_model.py --push <user>/speedtrap-vlm       # also upload (asks the Hub for your login)

The folder holds:

    config.json          what inference needs: base model, experiment, image size, cameras, CAN normalization
    model.safetensors    the trained weights only (LoRA, vision projector, CAN encoder; ~170 MB in float32).
                         The frozen Qwen3.5-2B weights come from the base model's own repo.
    README.md            the model card, with the run's evaluation scores
    assets/              the two README figures the card shows (teaser, CAN ablation)
    examples/            a few held-out keyframes (6 camera images at the model's size, CAN, questions)
                         for the Gradio demo (app.py); --no-examples leaves them out

Only checkpoint files are read and copied: the 2B model is never loaded, so this runs on the CPU in
seconds. Load the result with inference.Predictor.from_pretrained(<folder or repo id>).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from inference import FORMAT, model_config  # noqa: E402
from models import EXPORT_FILE, pack_export  # noqa: E402

REPO_URL = "https://github.com/1chimaruGin/speedtrap-vlm"
DEFAULT_RUN = ROOT / "storage/runs/image_can_512_10ep"
DEMO_FILES = [ROOT / "assets/demo.json", ROOT / "assets/scene_demo.json"]
WANDB_URL = "https://forge.coreweave.com/wandb/1chimarugin-lumina/speedtrap-vlm"
CARD_FIGURES = [ROOT / "assets/teaser.png", ROOT / "assets/behavior_accuracy.png"]  # shown on the model card


def export_weights(checkpoint: Path, out: Path) -> int:
    """trainable.pt (+ can_encoder.pt) -> out/model.safetensors. Returns the parameter count."""
    from safetensors.torch import save_file

    trainable = torch.load(checkpoint / "trainable.pt", map_location="cpu")
    can_file = checkpoint / "can_encoder.pt"
    can = torch.load(can_file, map_location="cpu") if can_file.exists() else None
    state = pack_export(trainable, can)
    save_file(state, out / EXPORT_FILE, metadata={"format": FORMAT})
    return sum(t.numel() for t in state.values())


def demo_examples(demo_files: list[Path]) -> list[dict]:
    """Keyframes from the README demos (assets/*.json), each with its questions and references."""
    out = []
    for f in demo_files:
        if not f.exists():
            continue
        data = json.loads(f.read_text())
        for d in data if isinstance(data, list) else [data]:
            qa = []
            if "behavior" in d:
                qa.append({"category": "behavior", "question": d["behavior"]["question"],
                           "reference": d["behavior"]["reference"]})
            qa += [{"category": q["category"], "question": q["question"], "reference": q["reference"]}
                   for q in d.get("other", []) + d.get("qa", [])]
            out.append({"keyframe": d["keyframe"], "scene": d["scene"], "images": d["images"],
                        "can": {k: d["can"][k] for k in ("speed_kmh", "accel", "yaw_rate", "steer")}, "qa": qa})
    return out


def export_examples(examples: list[dict], image_dirs: list[Path], size: tuple[int, int], out: Path) -> list[dict]:
    """Copy each example's camera images, resized to the model's size, to out/examples/<keyframe>/."""
    written = []
    for ex in examples:
        folder = out / "examples" / ex["keyframe"]
        folder.mkdir(parents=True, exist_ok=True)
        images = {}
        for rel in ex["images"]:
            src = next((d / rel for d in image_dirs if (d / rel).exists()), None)
            if src is None:
                raise SystemExit(f"image not found in {[str(d) for d in image_dirs]}: {rel}")
            cam = rel.split("/")[0]
            with Image.open(src) as im:
                same_size = im.size == size
                if not same_size:
                    im.convert("RGB").resize(size, Image.BICUBIC).save(folder / f"{cam}.jpg", quality=95)
            if same_size:  # an image-cache file: copy the bytes, so the demo sees exactly what eval saw
                shutil.copyfile(src, folder / f"{cam}.jpg")
            images[cam] = f"examples/{ex['keyframe']}/{cam}.jpg"
        written.append({**ex, "images": images})
    (out / "examples" / "examples.json").write_text(json.dumps(written, indent=1))
    return written


def pct(x) -> str:
    return "–" if x is None else f"{100 * x:.1f}%"


def num(x, digits=3) -> str:
    return "–" if x is None else f"{x:.{digits}f}"


def model_card(config: dict, run_dir: Path, n_params: int, n_examples: int, repo_id: str | None = None,
               figures: bool = False) -> str:
    """README.md for the Hub, with the scores from the run's eval_*.json.

    repo_id fills in the code snippets (a placeholder without it); figures=True shows the README figures that
    export_figures() copied next to the card.
    """
    def load(name):
        p = run_dir / name
        return json.loads(p.read_text()) if p.exists() else {}

    beh, dl = load("eval_behavior.json"), load("eval_drivelm.json")
    lang, plan = dl.get("language", {}), dl.get("planning_language", {})
    src = config["source"]
    w, h = config["image_size"].split("x")
    n_cams = len(config["cameras"])
    can_line = (f"4 CAN values → {config['can_tokens']} tokens" if config["can_inputs"] else "no CAN input")
    repo = repo_id or "<this repo id>"
    tags = ["autonomous-driving", "vision-language-model", "driving-qa", "drivelm", "nuscenes", "can-bus", "lora"]
    front = "\n".join(["---", "license: cc-by-nc-sa-4.0", f"base_model: {config['base_model']}",
                       "pipeline_tag: image-text-to-text", "language:", "- en", "datasets:", "- OpenDriveLab/DriveLM",
                       "tags:", *[f"- {t}" for t in tags], "---"])
    badges = " ".join([
        f"[![GitHub](https://img.shields.io/badge/code-GitHub-3d8bfd?style=flat-square&logo=github)]({REPO_URL})",
        f"[![W&B](https://img.shields.io/badge/runs-W%26B-3d8bfd?style=flat-square&logo=weightsandbiases"
        f"&logoColor=white)]({WANDB_URL})",
        "[![License](https://img.shields.io/badge/weights-CC%20BY--NC--SA%204.0-3d8bfd?style=flat-square)]"
        "(https://creativecommons.org/licenses/by-nc-sa/4.0/)",
        f"[![Base](https://img.shields.io/badge/base-{config['base_model'].split('/')[-1].replace('-', '--')}"
        f"-3d8bfd?style=flat-square)](https://huggingface.co/{config['base_model']})",
    ])
    teaser = ('\n<img src="assets/teaser.png" width="100%" alt="A held-out nuScenes scene at 26 km/h: the '
              'camera-only model says driving slowly (wrong), the camera + CAN model says driving fast (right).">\n'
              if figures else "")
    ablation = ('\n<img src="assets/behavior_accuracy.png" width="100%" alt="Behavior accuracy on 388 held-out '
                'keyframes for five input ablations: speed class 83-86% with the real CAN, 55% without it.">\n'
                if figures else "")
    examples = (f" The [`examples/`](examples) folder holds {n_examples} held-out keyframes to try."
                if n_examples else "")
    return f"""{front}

<div align="center">

# speedtrap-vlm

**A 2B vision-language model that reads the car's own CAN bus.**

{badges}
{teaser}
</div>

[{config['base_model']}](https://huggingface.co/{config['base_model']}) fine-tuned on
[DriveLM-nuScenes](https://github.com/OpenDriveLab/DriveLM) to answer driving questions from **{n_cams} cameras and
the vehicle's CAN bus**: speed, acceleration, yaw rate and steering angle, which a small learned encoder turns into
{config['can_tokens']} tokens next to the images. Code, ablations and training logs are on
**[GitHub]({REPO_URL})**.

| | |
| --- | --- |
| **Input** | {n_cams} camera images at {w}×{h} · {can_line} · a question |
| **Output** | a free-text answer: perception, prediction, planning or the car's own behavior |
| **Weights here** | {n_params / 1e6:.0f}M trained parameters: LoRA r={config['lora_r']}, the vision projector, the CAN encoder |
| **Training** | `{config['experiment']}`, {src['epochs']:g} epochs on one 16 GB GPU · checkpoint `{src['checkpoint']}` |

## Why the CAN bus

From single camera frames, the model gets the car's speed class right about half the time. Adding the real CAN
signal lifts that to 83–86%, while CAN taken from a *different* scene does nothing, so the gain is the signal
itself, not the extra parameters. (Controlled ablation: five models, same data, schedule and seed, 384×224,
5 epochs.)
{ablation}
## Results

This model, on the 388 keyframes of 68 held-out nuScenes scenes with DriveLM's own question selection
(2,807 questions):

| DriveLM accuracy | Match F1 | Perception BLEU-4 · ROUGE-L · CIDEr | Planning BLEU-4 · CIDEr | Behavior exact | Speed | Steering |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **{pct(dl.get('accuracy'))}** | **{num(dl.get('match_f1'), 1)}** | {num(lang.get('BLEU-4'))} · {num(lang.get('ROUGE-L'))} · {num(lang.get('CIDEr'))} | {num(plan.get('BLEU-4'))} · {num(plan.get('CIDEr'), 2)} | {pct(beh.get('exact_match'))} | {pct(beh.get('speed_accuracy'))} | {pct(beh.get('steering_accuracy'))} |

Match F1 scores object positions in the answers. The scores follow DriveLM's challenge rules with three differences
(exact match on free text, a regex tokenizer, no GPT score), so they compare runs of this project, not entries on
the DriveLM leaderboard. [How it is scored]({REPO_URL}/blob/main/docs/EVALUATION.md).

## Quick start

This repo holds only what training changed; the frozen base model loads from its own repo. You need the project's
code and a CUDA GPU with about 6 GB free (bfloat16):

```bash
git clone {REPO_URL} && cd speedtrap-vlm
pip install -r requirements-train.txt
```

```python
from PIL import Image
from inference import Predictor, Sample

predictor = Predictor.from_pretrained("{repo}")
sample = Sample(
    "Predict the behavior of the ego vehicle.",
    images={{cam: Image.open(f"{{cam}}.jpg") for cam in predictor.cameras}},
    can={{"speed_kmh": 23.2, "accel": 0.18, "yaw_rate": -0.002, "steer": -0.03}},  # m/s², rad/s, rad
)
print(predictor.answer([sample])[0])
```

Or open the Gradio demo: `python app.py --model {repo}`.{examples}

## Limitations

- **City driving only.** nuScenes is slow urban traffic in Boston and Singapore (mean 17 km/h). The speed classes
  ("driving fast" has a median of 26 km/h) do not transfer to highways.
- **Behavior is the car's own motion,** which the CAN bus measures directly, so the gain from CAN there is expected.
  Perception and planning answers depend on the cameras.
- **One seed, no separate test split.** Differences of a point or two between runs are noise.
- **A research model.** It is not validated for, and must not be used in, any vehicle or safety decision.

## License

The weights are trained on DriveLM and nuScenes, both CC BY-NC-SA 4.0, so they are released under the same
non-commercial terms. The base model, [{config['base_model']}](https://huggingface.co/{config['base_model']}), is
Apache 2.0. The example images are from nuScenes (© Motional), CC BY-NC-SA 4.0. The code is MIT.

## Citation

```bibtex
@misc{{speedtrapvlm2026,
  title        = {{speedtrap-vlm: Teaching a Vision-Language Model to Read the Car's CAN Bus}},
  author       = {{Kyi Thar Hein}},
  year         = {{2026}},
  howpublished = {{\\url{{{REPO_URL}}}}}
}}
```

Please also cite [DriveLM](https://github.com/OpenDriveLab/DriveLM) and [nuScenes](https://www.nuscenes.org/).
Built with [Qwen3.5](https://huggingface.co/{config['base_model']}), 🤗 Transformers and PEFT.
"""


def export_figures(out: Path) -> bool:
    """Copy the README figures the model card shows (light versions) to out/assets/; False if any is missing."""
    if not all(f.exists() for f in CARD_FIGURES):
        return False
    (out / "assets").mkdir(exist_ok=True)
    for f in CARD_FIGURES:
        shutil.copyfile(f, out / "assets" / f.name)
    return True


def push(out: Path, repo_id: str, private: bool) -> str:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(folder_path=str(out), repo_id=repo_id, repo_type="model",
                      commit_message=f"Upload {out.name}")
    return f"https://huggingface.co/{repo_id}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", type=Path, default=DEFAULT_RUN, help="training run folder (default: the headline run)")
    ap.add_argument("--checkpoint", type=Path, default=None, help="default: the newest step_* in --run")
    ap.add_argument("--out", type=Path, default=ROOT / "storage/export/speedtrap-vlm")
    ap.add_argument("--no-examples", action="store_true", help="leave out the example keyframes")
    ap.add_argument("--push", metavar="REPO_ID", default=None, help="upload the folder to this Hugging Face model repo")
    ap.add_argument("--private", action="store_true", help="with --push: create the repo as private")
    args = ap.parse_args()

    config = model_config(args.run, args.checkpoint)
    checkpoint = args.checkpoint or args.run / config["source"]["checkpoint"]
    if args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True)

    n_params = export_weights(checkpoint, args.out)
    examples = []
    if not args.no_examples and config["cameras"]:
        run_args = json.loads((args.run / "config.json").read_text())["args"]
        manifest = json.loads((ROOT / run_args["data"] / "manifest.json").read_text())
        dirs = [ROOT / d for d in (run_args.get("image_cache"), manifest["image_root"]) if d not in (None, "None")]
        size = tuple(int(x) for x in config["image_size"].split("x"))
        examples = export_examples(demo_examples(DEMO_FILES), dirs, size, args.out)
    (args.out / "config.json").write_text(json.dumps(config, indent=1))
    figures = export_figures(args.out)
    card = model_card(config, args.run, n_params, len(examples), repo_id=args.push, figures=figures)
    (args.out / "README.md").write_text(card)

    size_mb = sum(p.stat().st_size for p in args.out.rglob("*") if p.is_file()) / 1e6
    print(f"exported {args.run.name}/{checkpoint.name} -> {args.out} "
          f"({n_params / 1e6:.1f}M parameters, {len(examples)} examples, {size_mb:.0f} MB)")
    if args.push:
        print("uploaded:", push(args.out, args.push, args.private))


if __name__ == "__main__":
    main()
