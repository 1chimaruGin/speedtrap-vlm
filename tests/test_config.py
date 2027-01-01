"""YAML configs: every file in configs/ parses, the command line overrides it, typos are refused,
and the training queue runs config files."""
import importlib.util
from pathlib import Path

import pytest

from data import EXPERIMENTS
from train import parse_args

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = sorted((ROOT / "configs").rglob("*.yaml"))


def test_there_are_configs():
    assert len(CONFIGS) >= 9


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: str(p.relative_to(ROOT / "configs")))
def test_every_config_parses(path):
    args = parse_args(["--config", str(path)])
    assert args.experiment in EXPERIMENTS
    assert args.output_dir.parts[:2] == ("storage", "runs")
    w, h = args.size
    assert w % 32 == 0 and h % 32 == 0


def test_headline_config_and_command_line_override():
    path = str(ROOT / "configs/scale_up/image_can_512_10ep.yaml")
    args = parse_args(["--config", path])
    assert (args.experiment, args.image_size, args.size, args.epochs) == ("image_can", "512x288", (512, 288), 10)
    assert args.output_dir == Path("storage/runs/image_can_512_10ep")
    assert parse_args(["--config", path, "--epochs", "1", "--lr", "1e-4"]).epochs == 1.0
    assert parse_args(["--config", path, "--lr", "1e-4"]).lr == 1e-4


def test_unknown_option_in_a_config_is_refused(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("experiment: image_can\nepochz: 3\n")
    with pytest.raises(SystemExit):
        parse_args(["--config", str(bad)])


def test_experiment_is_required(tmp_path):
    with pytest.raises(SystemExit):
        parse_args([])
    cfg = tmp_path / "no_experiment.yaml"
    cfg.write_text("epochs: 2\n")
    with pytest.raises(SystemExit):
        parse_args(["--config", str(cfg)])


def load_queue():
    spec = importlib.util.spec_from_file_location("train_queue", ROOT / "scripts/train_queue.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_queue_runs_a_config_into_its_output_dir():
    tq = load_queue()
    q = {"experiments": [], "suffix": "", "train_args": ["--num-workers", "2"]}
    entry = "configs/scale_up/image_can_512_10ep.yaml"
    assert tq.is_config(entry) and not tq.is_config("image_can")
    assert tq.label(entry) == "image_can_512_10ep"
    assert tq.run_dir(q, entry) == ROOT / "storage/runs/image_can_512_10ep"
    assert tq.train_command(q, entry)[1:] == ["train.py", "--config", entry, "--resume", "auto", "--num-workers", "2"]


def test_queue_still_runs_experiment_names():
    tq = load_queue()
    q = {"experiments": [], "suffix": "_5ep", "train_args": []}
    assert tq.run_dir(q, "can_only") == ROOT / "storage/runs/can_only_5ep"
    assert tq.train_command(q, "can_only")[1:] == ["train.py", "--experiment", "can_only", "--output-dir",
                                                   "storage/runs/can_only_5ep", "--resume", "auto"]
