"""The Edit ReGen models: the ReGen editors on Qwen3, their LoRA, losses and checkpoints.

``regen`` holds the model classes and their tokenizer, ``objectives`` how a
span's frames are trained and read back, ``losses`` the gate and replacement
losses, ``lora`` the native decoder LoRA, ``checkpoints`` the ``model.pth``
format, and ``factory`` the registry that loads a model by ``llm_name``.
"""

from .checkpoints import (
    load_model_checkpoint,
    resolve_model_checkpoint,
    save_model_checkpoint,
)
from .factory import (
    NON_CONDITIONED_REGEN_LLM_NAMES,
    TEXT_PROFILE_CONDITIONED_REGEN_LLM_NAMES,
    AutoModelForCausalLM,
    load_model_and_tokenizer,
    model_to_llm_for_causal_cls,
    model_to_tokenizer,
)
from .lora import (
    assert_fresh_lora,
    inject_qwen_attention_lora,
    lora_named_parameters,
)
from .regen import RegenTokenizer

__all__ = [
    "AutoModelForCausalLM",
    "NON_CONDITIONED_REGEN_LLM_NAMES",
    "RegenTokenizer",
    "TEXT_PROFILE_CONDITIONED_REGEN_LLM_NAMES",
    "assert_fresh_lora",
    "inject_qwen_attention_lora",
    "load_model_and_tokenizer",
    "load_model_checkpoint",
    "lora_named_parameters",
    "model_to_llm_for_causal_cls",
    "model_to_tokenizer",
    "resolve_model_checkpoint",
    "save_model_checkpoint",
]
