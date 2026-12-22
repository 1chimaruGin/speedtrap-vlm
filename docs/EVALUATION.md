# Evaluation and inference

```bash
python eval.py --run storage/runs/image_can_5ep                    # all 388 held-out behavior questions
python eval.py --run storage/runs/image_can_5ep --category planning --limit 200   # free text: exact match only
python eval.py --run storage/runs/image_can_5ep --category drivelm  # DriveLM-style scores on 2,807 questions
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

To redraw the README figures from your own runs:

```bash
python scripts/make_demo.py          # answers of all five runs on two held-out keyframes -> assets/demo.json (GPU)
python scripts/make_scene_demo.py    # the headline model on 6 perception/prediction/planning questions -> assets/scene_demo.json (GPU)
python scripts/make_gif.py           # animated drive through a held-out scene (--pick best / rule) -> assets/drive.gif (CPU, uses eval.py output)
python scripts/make_figures.py       # assets/*.png, including the scale-up figure if those runs exist (CPU)
```

[← back to the README](../README.md)
