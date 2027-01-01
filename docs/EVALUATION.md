# Evaluation and inference

```bash
python eval.py --run storage/runs/image_can_5ep                    # all 388 held-out behavior questions
python eval.py --run storage/runs/image_can_5ep --category planning --limit 200   # free text: exact match only
python eval.py --run storage/runs/image_can_5ep --category drivelm  # DriveLM-style scores on 2,807 questions
python eval.py --run storage/runs/comma2k19_image_can_1ep --category comma2k19  # see DATA.md, section 5
python inference.py --run storage/runs/image_can_5ep --keyframe <id> [--question "..."]
```

`eval.py` generates answers greedily, in batches, with the newest checkpoint of the run (or `--checkpoint`). It writes every prediction to `<run>/eval_<category>.jsonl` and the scores to `<run>/eval_<category>.json`. Behavior answers are scored on the whole sentence and on each of their two parts: steering (5 classes) and speed (5 classes). For `can_swapped`, evaluation uses swapped CAN too, as in training. Scoring one run takes about 1.5 minutes on the RTX 5070 Ti.

## DriveLM-style scores (`--category drivelm`)

DriveLM's challenge does not score every question. For each keyframe it picks a few and scores each in one of four ways (`challenge/extract_data.py` and `challenge/evaluation.py` in the [DriveLM repository](https://github.com/OpenDriveLab/DriveLM)). `utils/drivelm_metrics.py` uses the same rules on our 388 held-out keyframes:

| What | Questions | Score |
| --- | --- | --- |
| Accuracy | every behavior question (388), the first "moving status" question (358), the first yes/no prediction question (388) | exact match |
| Language | the first perception answer that names every important object (388) | BLEU-1 to 4, ROUGE-L, CIDEr |
| Match | the first prediction answer that lists every important object's coordinates (121) | F1: a predicted point counts when it is within 16 px (\|dx\| + \|dy\|) of an unmatched reference point |
| GPT | three planning questions per keyframe (1,164) | an LLM judge, 0–100: **not computed** (needs a paid API). We report the language metrics on these answers instead |

Where this differs from the official script:

- **Accuracy stays free text.** The challenge turns behavior and moving-status questions into 4-way multiple choice. Our models were trained on the free-text answers, and exact match on them is stricter: a random pick among 4 options already scores 25%.
- **Tokenization is a regex, not the Java PTB tokenizer**, which needs a Java runtime. BLEU, ROUGE-L and CIDEr compare fairly between our runs, but not digit-for-digit with the leaderboard.
- **Every tagged question is scored.** The official script skips later questions whose objects the model's first answer missed. Here every run answers the same 2,807 questions.
- **Match is F1 alone.** The official match score averages it with a GPT score.

So there is no single "DriveLM final score" here. The components are reported as they are. The match F1 matches the official function exactly (checked on 605 perturbed answers). Scoring one run takes about 25 minutes with the GPU to itself, or about 80 minutes while a training run shares it, mostly for the long object-list answers (up to 256 new tokens).

To redraw the README figures from your own runs (each is written twice, `<name>` and `<name>_dark`, for GitHub's light and dark themes; the shared look is in `scripts/figure_style.py`):

```bash
python scripts/make_demo.py          # answers of all five runs on two held-out keyframes -> assets/demo.json (GPU)
python scripts/make_scene_demo.py    # the headline model on 6 perception/prediction/planning questions -> assets/scene_demo.json (GPU)
python scripts/make_gif.py           # animated drive through a held-out scene (--pick best / rule) -> assets/drive.gif (CPU, uses eval.py output)
python scripts/make_figures.py       # every other figure, incl. scale-up and comma2k19 when those evals exist (CPU)
```

## Export, Hugging Face Hub and the demo

```bash
python scripts/export_model.py                                  # headline run -> storage/export/speedtrap-vlm (CPU, seconds)
python scripts/export_model.py --push <user>/speedtrap-vlm      # the same, then upload it as a model repo
python app.py                                                   # Gradio demo on the export (GPU on the first question)
python app.py --model <user>/speedtrap-vlm                      # or straight from the Hub
```

The export holds only what training changed: one `model.safetensors` (LoRA, vision projector and CAN encoder: 43M parameters, 172 MB in float32), a `config.json` with what inference needs (base model, experiment, image size, cameras, CAN normalization), a model card with the run's scores, and the three README demo keyframes as examples (`--no-examples` leaves them out). The frozen Qwen3.5-2B weights load from the base model's own repo. Exporting only copies tensors, so it never loads the 2B model.

`inference.Predictor` answers your own inputs instead of val records: camera images, CAN values and a question. It builds the prompt and the CAN vector with the same functions as the training dataset (`data.prompt_content`, `data.can_vector`), and a test checks the two match token for token:

```python
from inference import Predictor, Sample

predictor = Predictor.from_pretrained("storage/export/speedtrap-vlm")   # or a Hub repo id, or a run folder
sample = Sample("Predict the behavior of the ego vehicle.", images={cam: image, ...},
                can={"speed_kmh": 23.2, "accel": 0.18, "yaw_rate": -0.002, "steer": -0.03})
predictor.answer([sample])
```

The demo answers each question twice in one batch: with the CAN values set on the sliders, and with CAN marked missing. Move the speed slider and ask again to see the model read the CAN bus. The model loads on the first question, so the page opens at once and the GPU stays free until then. On a Hugging Face ZeroGPU Space, `app.py` asks for a GPU per question (`spaces.GPU`) when the `spaces` package is installed.

Weights trained on DriveLM and nuScenes inherit their CC BY-NC-SA 4.0 terms; the model card says so.

[← back to the README](../README.md)
