"""Model setup: Qwen3.5 with LoRA, and the CAN encoder."""
from .can_encoder import CanEncoder, CanInjector
from .qwen import LORA_TARGETS, load_model, load_trainable, to_device, trainable_state_dict

__all__ = ["LORA_TARGETS", "CanEncoder", "CanInjector", "load_model", "load_trainable", "to_device",
           "trainable_state_dict"]
