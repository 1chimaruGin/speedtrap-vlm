# Evaluation and inference

```bash
python eval.py --run storage/runs/image_can_5ep                    # all 388 held-out behavior questions
python eval.py --run storage/runs/image_can_5ep --category planning --limit 200   # free text: exact match only
python inference.py --run storage/runs/image_can_5ep --keyframe <id> [--question "..."]
```

`eval.py` generates answers greedily, in batches, with the newest checkpoint of the run (or `--checkpoint`). It writes every prediction to `<run>/eval_<category>.jsonl` and the scores to `<run>/eval_<category>.json`. Behavior answers are scored on the whole sentence and on each of their two parts: steering (5 classes) and speed (5 classes). For `can_swapped`, evaluation uses swapped CAN too, as in training. Scoring one run takes about 1.5 minutes on the RTX 5070 Ti.

To redraw the README figures from your own runs:

```bash
python scripts/make_demo.py          # answers of all five runs on two held-out keyframes -> assets/demo.json (GPU)
python scripts/make_scene_demo.py    # image_can on 6 perception/prediction/planning questions -> assets/scene_demo.json (GPU)
python scripts/make_gif.py           # animated drive through a held-out scene (--pick best / rule) -> assets/drive.gif (CPU, uses eval.py output)
python scripts/make_figures.py       # assets/*.png (CPU)
```

[← back to the README](../README.md)
