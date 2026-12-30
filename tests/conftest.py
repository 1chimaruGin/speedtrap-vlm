"""Shared test fixtures.

Everything runs on the CPU in a few seconds. The model tests use a tiny randomly initialised
Qwen3.5 (about 0.3M parameters) with the real architecture: Gated DeltaNet and attention layers,
a vision tower and its projector. Only tests marked `network` download anything (the Qwen3.5-2B
processor, no weights).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TINY_VOCAB = 512
TINY_IMAGE_TOKEN, TINY_VISION_START, TINY_VISION_END = 500, 502, 503
TINY_CAN_TOKEN = 510


@pytest.fixture(scope="session")
def tiny_qwen_dir(tmp_path_factory) -> Path:
    """A tiny random Qwen3.5 saved with save_pretrained, so SpeedtrapVLM.build can load it."""
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    text = dict(
        hidden_size=64, intermediate_size=128, num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        num_attention_heads=2, num_key_value_heads=1, head_dim=32,
        linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=16, linear_value_head_dim=16,
        vocab_size=TINY_VOCAB, max_position_embeddings=512, tie_word_embeddings=True, eos_token_id=2,
        rope_parameters={"mrope_interleaved": True, "mrope_section": [2, 2, 4], "rope_type": "default",
                         "rope_theta": 10000, "partial_rotary_factor": 0.5},
    )
    vision = dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64, patch_size=16,
                  spatial_merge_size=2, temporal_patch_size=2, num_position_embeddings=64, deepstack_visual_indexes=[])
    cfg = Qwen3_5Config(text_config=text, vision_config=vision, image_token_id=TINY_IMAGE_TOKEN, video_token_id=501,
                        vision_start_token_id=TINY_VISION_START, vision_end_token_id=TINY_VISION_END,
                        tie_word_embeddings=True)
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("tiny_qwen")
    Qwen3_5ForConditionalGeneration(cfg).save_pretrained(path)
    return path


@pytest.fixture(scope="session")
def qwen_processor():
    """The real Qwen3.5-2B processor at 64x64 images (2x2 = 4 tokens per image)."""
    from data import load_processor

    return load_processor("Qwen/Qwen3.5-2B", image_size=(64, 64))
