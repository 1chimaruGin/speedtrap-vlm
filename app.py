#!/usr/bin/env python3
"""Gradio demo: ask the model about a driving scene and see what the CAN bus changes.

    python app.py                                   # the local export (scripts/export_model.py)
    python app.py --model <user>/speedtrap-vlm      # or a Hugging Face Hub repo
    python app.py --share                           # plus a temporary public link

Every question is answered twice, in one batch: with the CAN values you set, and with CAN marked
missing (the encoder's learned "missing" vectors). Move the speed slider and ask again to see the
model read it. The model loads on the first question, not at start-up, so the page opens at once
and the GPU stays free until it is used (about 6 GB in bfloat16).
"""
from __future__ import annotations

import argparse
import json
import os
import threading
from pathlib import Path

import gradio as gr

from data import EXPERIMENTS
from inference import Predictor, Sample

DEFAULT_MODEL = os.environ.get("SPEEDTRAP_MODEL", str(Path(__file__).parent / "storage/export/speedtrap-vlm"))
GRID = ["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"]
QUESTIONS = [
    "Predict the behavior of the ego vehicle.",
    "What are the important objects in the current scene? Those objects will be considered for the future "
    "reasoning and driving decision.",
    "What is the target action of the ego vehicle?",
    "In this scenario, what are safe actions to take for the ego vehicle?",
]
REPO_URL = "https://github.com/1chimaruGin/speedtrap-vlm"

try:  # on a Hugging Face ZeroGPU Space, a GPU is attached only while a decorated call runs
    import spaces

    on_gpu = spaces.GPU
except ImportError:
    def on_gpu(fn):
        return fn


def model_files(source: str) -> Path:
    """The folder with config.json and examples/: the export itself, or those files from the Hub
    (the weights are downloaded only when the model loads)."""
    if Path(source).exists():
        return Path(source)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(source, allow_patterns=["config.json", "examples/*"]))


class Demo:
    def __init__(self, source: str, device: str = "cuda"):
        self.source, self.device = source, device
        self.folder = model_files(source)
        self.config = json.loads((self.folder / "config.json").read_text())
        self.exp = EXPERIMENTS[self.config["experiment"]]
        self.uses_can = self.exp.can_mode != "none"
        self._predictor, self._lock = None, threading.Lock()

    @property
    def predictor(self) -> Predictor:
        with self._lock:
            if self._predictor is None:
                self._predictor = Predictor.from_pretrained(self.source, device=self.device)
        return self._predictor

    def examples(self) -> list[list]:
        """One row per (example keyframe, question): 6 image paths, 4 CAN values, question, reference."""
        path = self.folder / "examples" / "examples.json"
        rows = []
        for ex in json.loads(path.read_text()) if path.exists() else []:
            images = [str(self.folder / ex["images"][cam]) for cam in GRID]
            can = [ex["can"][k] for k in ("speed_kmh", "accel", "yaw_rate", "steer")]
            rows += [images + can + [q["question"], q["reference"]] for q in ex["qa"]]
        return rows

    @on_gpu
    def ask(self, *values) -> tuple[str, str]:
        images = dict(zip(GRID, values[:6], strict=True))
        speed, accel, yaw_rate, steer, question = values[6:11]
        if self.exp.use_images and any(images[c] is None for c in self.config["cameras"]):
            raise gr.Error("Add all six camera images, or pick an example below.")
        if not (question or "").strip():
            raise gr.Error("Ask a question.")
        can = {"speed_kmh": speed, "accel": accel, "yaw_rate": yaw_rate, "steer": steer}
        samples = [Sample(question, images, can)] + ([Sample(question, images, None)] if self.uses_can else [])
        answers = self.predictor.answer(samples)
        return answers[0], answers[1] if self.uses_can else ""


def build_ui(demo: Demo) -> gr.Blocks:
    cfg = demo.config
    with gr.Blocks(title="speedtrap-vlm") as ui:
        gr.Markdown(
            f"# 🚗 speedtrap-vlm\n"
            f"Driving-scene questions answered by [{cfg['base_model']}](https://huggingface.co/{cfg['base_model']}) "
            f"fine-tuned on DriveLM-nuScenes, from **six cameras and the vehicle's CAN bus**. "
            f"[Code and results]({REPO_URL}) · experiment `{cfg['experiment']}`, "
            f"{cfg['image_size'].replace('x', '×')} images.\n\n"
            f"<sub>A research model trained on city driving in Boston and Singapore. Not for use in any vehicle.</sub>")

        with gr.Row(equal_height=True):
            with gr.Column(scale=3):
                cams = {}
                for row in (GRID[:3], GRID[3:]):
                    with gr.Row():
                        for cam in row:
                            label = cam.removeprefix("CAM_").replace("_", " ").title()
                            cams[cam] = gr.Image(type="pil", label=label, height=150, sources=["upload"])
            with gr.Column(scale=2):
                gr.Markdown("**Vehicle state (CAN bus)**")
                speed = gr.Slider(0, 100, value=20, step=0.1, label="Speed (km/h)")
                accel = gr.Slider(-5, 5, value=0, step=0.01, label="Longitudinal acceleration (m/s²)")
                yaw_rate = gr.Slider(-1, 1, value=0, step=0.001, label="Yaw rate (rad/s, + = left)")
                steer = gr.Slider(-8, 8, value=0, step=0.01, label="Steering wheel angle (rad, + = left)")

        question = gr.Dropdown(QUESTIONS, value=QUESTIONS[0], allow_custom_value=True, label="Question",
                               info="Pick one or type your own.")
        ask = gr.Button("Ask", variant="primary")
        with gr.Row():
            with_can = gr.Textbox(label="Answer with CAN" if demo.uses_can else "Answer", lines=4)
            without_can = gr.Textbox(label="Answer with CAN missing", lines=4, visible=demo.uses_can)
            reference = gr.Textbox(label="Reference answer (DriveLM, for the examples)", lines=4)

        inputs = [*cams.values(), speed, accel, yaw_rate, steer, question]
        examples = demo.examples()
        if examples:
            gr.Examples(examples, inputs=[*inputs, reference], examples_per_page=6,
                        label="Held-out nuScenes keyframes (never seen in training)")
        ask.click(demo.ask, inputs=inputs, outputs=[with_can, without_can])
    return ui


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default=DEFAULT_MODEL, help="exported folder or Hugging Face Hub repo id")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--share", action="store_true", help="also serve on a temporary public gradio.live link")
    ap.add_argument("--port", type=int, default=None)
    args = ap.parse_args()

    demo = Demo(args.model, args.device)
    build_ui(demo).queue(max_size=8).launch(share=args.share, server_port=args.port, theme=gr.themes.Soft(),
                                            allowed_paths=[str(demo.folder)])


if __name__ == "__main__":
    main()
