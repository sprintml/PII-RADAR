"""What an export reads: the training envelope, the fields its run renders, and the stock Qwen3 decoder."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from omegaconf import OmegaConf
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

from src.edit_regen.data.contracts import DEFAULT_MIXTURE, MIXTURES
from src.edit_regen.hub.modeling_regen import ATTENTION_MODES, REPLACEMENT_OBJECTIVES

# The checkpoint envelopes an export reads, and whether each reads a profile:
# ReGen's own, and the unconditioned ablation, whose rows are the document alone.
PROFILE_CONDITIONED = {"text_profile_conditioned_regen": True, "non_conditioned_regen": False}


def _envelope(path: str | Path, keys: tuple[str, ...], **load_options: Any) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=True, **load_options)
    if not isinstance(payload, dict) or any(key not in payload for key in keys):
        raise ValueError(f"{path} is not a {{metadata, state_dict}} checkpoint envelope")
    return payload


def load_metadata(path: str | Path) -> dict[str, Any]:
    """The envelope's metadata alone; the weights stay memory-mapped and unread."""
    return dict(_envelope(path, ("metadata",), mmap=True)["metadata"])


def _expect(metadata: dict[str, Any], **expected: Any) -> None:
    """Each key must equal its value, or be one of them when the value is a tuple."""
    bad = {
        key: (metadata.get(key), value)
        for key, value in expected.items()
        if (metadata.get(key) not in value if isinstance(value, tuple) else metadata.get(key) != value)
    }
    if bad:
        raise ValueError(f"checkpoint metadata mismatch (found, expected): {bad}")


def load_regen(path: str | Path) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Return the ReGen metadata and state dict after structural checks.

    The envelope records how the checkpoint attends, the objective its frames
    were trained under and whether it reads a profile; the exported model
    implements each variant ``modeling_regen`` names, and refuses the rest here.
    """
    payload = _envelope(path, ("metadata", "state_dict"))
    metadata, state = dict(payload["metadata"]), dict(payload["state_dict"])
    _expect(
        metadata,
        checkpoint_type=tuple(PROFILE_CONDITIONED),
        format_version=1,
        qwen_attention_mode=ATTENTION_MODES,
        objective=REPLACEMENT_OBJECTIVES,
        decoder_state=("merged_full", "explicit_lora"),
    )
    if PROFILE_CONDITIONED[metadata["checkpoint_type"]]:
        _expect(metadata, input_layout="text-profile-prefix-v1")
        if metadata.get("profile_separator_id") is None or metadata["profile_separator_id"] == metadata.get("slot_token_id"):
            raise ValueError("the checkpoint does not record a profile separator distinct from PAD")
    if int(metadata["upsample_factor"]) < 1 or metadata.get("slot_token_id") is None:
        raise ValueError("the checkpoint does not record a usable CTC frame factor and blank")
    return metadata, state


def profile_fields_of(checkpoint: str | Path) -> tuple[str, ...]:
    """The fields a checkpoint's run reads, in render order: its mixture's schema, v7's for a run before mixtures."""
    from src.edit_regen.config import run_config_path

    source = run_config_path(checkpoint)
    data = {} if source is None else OmegaConf.to_container(OmegaConf.load(source)).get("data") or {}
    return tuple(MIXTURES[data.get("mixture", DEFAULT_MIXTURE)].schema.keys)


def qwen_tokenizer_and_config(metadata: dict[str, Any]) -> tuple[Any, Qwen3Config]:
    """The decoder's tokenizer (left padding, as in training) and its bf16 config."""
    repo, revision = metadata["base_model_name_or_path"], metadata["qwen_revision"]
    tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision, padding_side="left")
    llm_config = Qwen3Config.from_pretrained(repo, revision=revision)
    llm_config.dtype = torch.bfloat16
    return tokenizer, llm_config


def stock_qwen_state(metadata: dict[str, Any]) -> dict[str, torch.Tensor]:
    """The frozen Qwen3 weights a LoRA checkpoint sits on, without the tied ``lm_head``."""
    qwen = Qwen3ForCausalLM.from_pretrained(
        metadata["base_model_name_or_path"], revision=metadata["qwen_revision"], dtype=torch.bfloat16
    )
    state = {}
    for name, value in qwen.state_dict().items():
        if name == "lm_head.weight":  # tied to model.embed_tokens.weight
            continue
        if not name.startswith("model."):
            raise ValueError(f"unexpected Qwen3 key {name}")
        state[name] = value.detach().clone()
    del qwen
    return state
