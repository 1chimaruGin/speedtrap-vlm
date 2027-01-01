"""dvc.yaml stays in step with configs/: every config is a training stage and vice versa, each stage
points at a config with the same run folder and image size (comma2k19 runs: the same data folder). Reads the YAML; DVC itself is not needed."""
from pathlib import Path

import yaml

from train import load_config

ROOT = Path(__file__).resolve().parents[1]
PIPELINE = yaml.safe_load((ROOT / "dvc.yaml").read_text())
RUNS = next(v["runs"] for v in PIPELINE["vars"] if "runs" in v)
DRIVELM_RUNS = next(v["drivelm_runs"] for v in PIPELINE["vars"] if "drivelm_runs" in v)
COMMA2K19_RUNS = next(v["comma2k19_runs"] for v in PIPELINE["vars"] if "comma2k19_runs" in v)


def test_every_config_has_a_training_stage_and_back():
    configs = {str(p.relative_to(ROOT)) for p in (ROOT / "configs").rglob("*.yaml")}
    assert {r["config"] for r in RUNS.values()} | set(COMMA2K19_RUNS.values()) == configs


def test_stage_keys_match_the_configs():
    for key, run in RUNS.items():
        cfg = load_config(ROOT / run["config"])
        assert cfg["output_dir"] == f"storage/runs/{key}", key
        assert cfg.get("image_size", "384x224") == run["size"], key


def test_comma2k19_stage_keys_match_the_configs():
    for key, config in COMMA2K19_RUNS.items():
        cfg = load_config(ROOT / config)
        assert cfg["output_dir"] == f"storage/runs/{key}", key
        assert cfg["data"] == "storage/comma2k19", key


def test_drivelm_runs_are_runs():
    assert set(DRIVELM_RUNS) <= set(RUNS)
    assert set(PIPELINE["stages"]["cache_images"]["foreach"]) >= {r["size"] for r in RUNS.values()}
