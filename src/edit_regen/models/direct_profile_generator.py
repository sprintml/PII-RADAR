"""Adapter-only Qwen language model for direct profile generation."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import snapshot_download
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.edit_regen.data.cache_utils import tokenizer_fingerprint
from src.edit_regen.data.profiles.paired import QWEN_REPOSITORY, QWEN_REVISION
from src.edit_regen.models.checkpoints import state_dict_sha256
from src.edit_regen.models.lora import (
    LoRAInventory,
    inject_qwen_attention_lora,
    lora_named_parameters,
    lora_state_dict,
)

CHECKPOINT_FORMAT = "direct-profile-qwen-lora-v1"
LORA_RANK = 8
LORA_ALPHA = 8.0
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
QWEN_TOKENIZER_FINGERPRINT = (
    "85f34e938f323fbc7155401f4fca0e571be0936ef9027c95c4a5a4b03912a58d"
)


def resolve_pinned_qwen_snapshot() -> Path:
    """Resolve a local Qwen checkpoint snapshot pinned to campaign revision."""
    snapshot = Path(
        snapshot_download(
            repo_id=QWEN_REPOSITORY,
            revision=QWEN_REVISION,
            local_files_only=True,
        )
    ).resolve()
    if snapshot.name != QWEN_REVISION:
        raise RuntimeError(
            f"Resolved Qwen revision {snapshot.name!r}, expected {QWEN_REVISION!r}"
        )
    required = {"config.json", "model.safetensors", "tokenizer.json"}
    missing = sorted(name for name in required if not (snapshot / name).is_file())
    if missing:
        raise RuntimeError(f"Pinned local Qwen snapshot is incomplete: {missing}")
    return snapshot


def load_tokenizer(*, padding_side: str = "right") -> AutoTokenizer:
    """Load the pinned tokenizer with an explicit EOS/pad identity contract."""
    if padding_side not in {"left", "right"}:
        raise ValueError("padding_side must be 'left' or 'right'")
    snapshot = resolve_pinned_qwen_snapshot()
    tokenizer = AutoTokenizer.from_pretrained(
        str(snapshot),
        local_files_only=True,
        use_fast=True,
        padding_side=padding_side,
    )
    if tokenizer.eos_token_id is None:
        raise RuntimeError("Pinned Qwen tokenizer has no EOS token")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    actual = tokenizer_fingerprint(tokenizer)
    if actual != QWEN_TOKENIZER_FINGERPRINT:
        raise RuntimeError(
            "Pinned Qwen tokenizer fingerprint changed: "
            f"{actual} != {QWEN_TOKENIZER_FINGERPRINT}"
        )
    return tokenizer


class DirectProfileGenerator(nn.Module):
    """Frozen decoder with trainable Qwen attention LoRA branches only."""

    def __init__(
        self,
        base: nn.Module,
        *,
        tokenizer_fingerprint_value: str,
        expected_layers: int | None = 28,
        rank: int = LORA_RANK,
        alpha: float = LORA_ALPHA,
    ) -> None:
        super().__init__()
        base.requires_grad_(False)
        self.base = base
        self.tokenizer_fingerprint = str(tokenizer_fingerprint_value)
        self.inventory: LoRAInventory = inject_qwen_attention_lora(
            self.base,
            rank=int(rank),
            alpha=float(alpha),
            dropout=0.0,
            targets=LORA_TARGETS,
            expected_layers=expected_layers,
        )
        trainable = lora_named_parameters(self)
        if not trainable:
            raise RuntimeError("LoRA injection created no trainable parameters")
        invalid = [
            name
            for name, parameter in self.named_parameters()
            if parameter.requires_grad
            and not (name.endswith(".lora_A") or name.endswith(".lora_B"))
        ]
        if invalid:
            raise RuntimeError(f"Non-LoRA parameters remained trainable: {invalid[:4]}")

    @classmethod
    def load_pinned(
        cls,
        device: str | torch.device,
        *,
        dtype: torch.dtype = torch.bfloat16,
        attention_backend: str = "sdpa",
    ) -> "DirectProfileGenerator":
        snapshot = resolve_pinned_qwen_snapshot()
        base = AutoModelForCausalLM.from_pretrained(
            str(snapshot),
            local_files_only=True,
            dtype=dtype,
            attn_implementation=attention_backend,
        )
        tokenizer = load_tokenizer()
        base.config.use_cache = True
        base.to(device)
        return cls(base, tokenizer_fingerprint_value=tokenizer_fingerprint(tokenizer))

    @property
    def config(self):
        return self.base.config

    def get_decoder(self):
        return self.base.get_decoder()

    def forward(self, *args, **kwargs):
        return self.base(*args, **kwargs)

    def generate(self, *args, **kwargs):
        return self.base.generate(*args, **kwargs)

    def checkpoint_metadata(self) -> dict[str, Any]:
        state = self.adapter_state_dict()
        return {
            "format": CHECKPOINT_FORMAT,
            "base_repository": QWEN_REPOSITORY,
            "base_revision": QWEN_REVISION,
            "tokenizer_fingerprint": self.tokenizer_fingerprint,
            "lora_rank": self.inventory.rank,
            "lora_alpha": self.inventory.alpha,
            "lora_dropout": self.inventory.dropout,
            "lora_targets": list(self.inventory.targets),
            "lora_modules": len(self.inventory.module_names),
            "lora_parameters": self.inventory.parameter_count,
            "adapter_state_sha256": state_dict_sha256(state),
        }

    def adapter_named_parameters(self) -> list[tuple[str, nn.Parameter]]:
        return lora_named_parameters(self)

    def adapter_parameters(self) -> list[nn.Parameter]:
        return [parameter for _, parameter in self.adapter_named_parameters()]

    def adapter_state_dict(self) -> dict[str, torch.Tensor]:
        return lora_state_dict(self)


def _cpu_adapter_state(model: DirectProfileGenerator) -> dict[str, torch.Tensor]:
    return {
        name: tensor.detach().cpu().contiguous()
        for name, tensor in model.adapter_state_dict().items()
    }


def save_adapter_checkpoint(
    path: str | Path,
    model: DirectProfileGenerator,
    *,
    trainer_state: Mapping[str, Any] | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
) -> Path:
    """Atomically save LoRA tensors plus optional resume state."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    adapter = _cpu_adapter_state(model)
    metadata = model.checkpoint_metadata()
    metadata["adapter_state_sha256"] = state_dict_sha256(adapter)
    payload: dict[str, Any] = {
        "metadata": metadata,
        "adapter_state": adapter,
        "trainer_state": dict(trainer_state or {}),
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler_state"] = scheduler.state_dict()
    try:
        torch.save(payload, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def load_adapter_checkpoint(
    path: str | Path,
    model: DirectProfileGenerator,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
) -> dict[str, Any]:
    """Strictly restore adapter weights and optional optimizer state."""
    source = Path(path)
    payload = torch.load(source, map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping):
        raise RuntimeError("Adapter checkpoint is not a mapping")

    metadata = payload.get("metadata")
    state = payload.get("adapter_state")
    if not isinstance(metadata, Mapping) or not isinstance(state, Mapping):
        raise RuntimeError("Adapter checkpoint lacks metadata or adapter state")

    expected = {
        "format": CHECKPOINT_FORMAT,
        "base_repository": QWEN_REPOSITORY,
        "base_revision": QWEN_REVISION,
        "tokenizer_fingerprint": model.tokenizer_fingerprint,
        "lora_rank": model.inventory.rank,
        "lora_alpha": model.inventory.alpha,
        "lora_dropout": model.inventory.dropout,
        "lora_targets": list(model.inventory.targets),
        "lora_modules": len(model.inventory.module_names),
        "lora_parameters": model.inventory.parameter_count,
    }
    mismatches = {
        key: {"checkpoint": metadata.get(key), "expected": value}
        for key, value in expected.items()
        if metadata.get(key) != value
    }
    if mismatches:
        raise RuntimeError(f"Adapter checkpoint identity mismatch: {mismatches}")

    state = {str(name): tensor for name, tensor in state.items()}
    expected_names = set(model.adapter_state_dict())
    if set(state) != expected_names:
        raise RuntimeError("Adapter checkpoint tensor names do not match the model")
    actual_hash = state_dict_sha256(state)
    if actual_hash != metadata.get("adapter_state_sha256"):
        raise RuntimeError("Adapter checkpoint tensor hash mismatch")

    missing, unexpected = model.load_state_dict(state, strict=False)
    missing_nonadapter = [
        name
        for name in missing
        if name.endswith(".lora_A") or name.endswith(".lora_B")
    ]
    if missing_nonadapter or unexpected:
        raise RuntimeError(
            f"Failed strict adapter restore: missing={missing_nonadapter}, "
            f"unexpected={unexpected}"
        )

    if optimizer is not None:
        if "optimizer_state" not in payload:
            raise RuntimeError(
                "Resume requested but checkpoint lacks optimizer state"
            )
        optimizer.load_state_dict(payload["optimizer_state"])
    if scheduler is not None:
        if "scheduler_state" not in payload:
            raise RuntimeError(
                "Resume requested but checkpoint lacks scheduler state"
            )
        scheduler.load_state_dict(payload["scheduler_state"])

    trainer_state = payload.get("trainer_state", {})
    if not isinstance(trainer_state, Mapping):
        raise RuntimeError("Adapter checkpoint trainer state is not a mapping")
    return dict(trainer_state)


__all__ = [
    "CHECKPOINT_FORMAT",
    "DirectProfileGenerator",
    "LORA_ALPHA",
    "LORA_RANK",
    "LORA_TARGETS",
    "load_adapter_checkpoint",
    "load_tokenizer",
    "QWEN_TOKENIZER_FINGERPRINT",
    "resolve_pinned_qwen_snapshot",
    "save_adapter_checkpoint",
]
