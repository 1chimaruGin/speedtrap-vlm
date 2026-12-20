"""The model, one class per part:

    VisionEncoder  (vision_encoder.py)  ViT (frozen) and projector (trained): camera images -> tokens
    CanEncoder     (can_encoder.py)     CAN values -> tokens at the <|can_pad|> places (CanInjector puts them there)
    LanguageModel  (llm.py)             language model with LoRA adapters
    SpeedtrapVLM   (vlm.py)             the parts put together: build, loss, generate, save, load
"""
from .can_encoder import CanEncoder, CanInjector
from .llm import LanguageModel
from .vision_encoder import VisionEncoder
from .vlm import SpeedtrapVLM

__all__ = ["CanEncoder", "CanInjector", "LanguageModel", "SpeedtrapVLM", "VisionEncoder"]
