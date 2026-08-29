"""Minimal native FP32 LoRA for frozen Qwen attention projections."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class LoRALinear(nn.Module):
    """A pristine frozen linear projection plus an unmerged FP32 LoRA branch."""

    def __init__(
        self,
        base: nn.Linear,
        *,
        rank: int,
        alpha: float,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")
        if float(dropout) != 0.0:
            raise ValueError("campaign LoRA dropout must be zero")
        self.base = base
        self.base.requires_grad_(False)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.dropout = nn.Dropout(float(dropout))
        # Historical reconstruction checkpoints used an FP32 LoRA update.
        # Long-story ReGen defaults to activation-dtype updates for memory, but
        # fixed-noise continuation can opt back into the checkpoint-era path.
        self.force_fp32_update = False
        self.lora_A = nn.Parameter(
            torch.empty(self.rank, base.in_features, device=base.weight.device, dtype=torch.float32)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(base.out_features, self.rank, device=base.weight.device, dtype=torch.float32)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, inputs: Tensor) -> Tensor:
        base_output = self.base(inputs)
        if self.force_fp32_update:
            values = self.dropout(inputs.float())
            update = F.linear(F.linear(values, self.lora_A), self.lora_B)
            return base_output + (update * self.scaling).to(
                dtype=base_output.dtype
            )
        # Keep FP32 master parameters/optimizer state, but let CUDA autocast
        # execute the adapter matmuls in the decoder activation dtype. Forcing
        # long ReGen story activations to FP32 here more than doubles retained
        # activation memory and defeats BF16 training.
        values = self.dropout(inputs)
        lora_a = self.lora_A.to(dtype=values.dtype)
        lora_b = self.lora_B.to(dtype=values.dtype)
        update = F.linear(F.linear(values, lora_a), lora_b)
        return base_output + (update * self.scaling).to(dtype=base_output.dtype)

    def use_checkpoint_era_arithmetic(self, enabled: bool = True) -> None:
        """Select the exact FP32 adapter update used by profile checkpoints."""
        if not isinstance(enabled, bool):
            raise TypeError("enabled must be a boolean")
        self.force_fp32_update = enabled


@dataclass(frozen=True)
class LoRAInventory:
    rank: int
    alpha: float
    dropout: float
    targets: tuple[str, ...]
    module_names: tuple[str, ...]
    parameter_count: int
    initial_a_sha256: str
    initial_b_sha256: str


def _tensor_sequence_sha256(tensors: list[Tensor]) -> str:
    digest = hashlib.sha256()
    for tensor in tensors:
        value = tensor.detach().cpu().contiguous()
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def inject_qwen_attention_lora(
    model: nn.Module,
    *,
    rank: int = 8,
    alpha: float = 8.0,
    dropout: float = 0.0,
    targets: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    expected_layers: int | None = 28,
) -> LoRAInventory:
    """Inject fresh q/k/v/o LoRA branches and leave every base tensor frozen."""
    decoder = model.get_decoder()
    layers = getattr(decoder, "layers", None)
    if layers is None:
        raise TypeError("Qwen decoder does not expose layers")
    if expected_layers is not None and len(layers) != int(expected_layers):
        raise ValueError(
            f"Expected {expected_layers} Qwen layers, found {len(layers)}"
        )
    if tuple(targets) != ("q_proj", "k_proj", "v_proj", "o_proj"):
        raise ValueError("LoRA targets must be exactly q/k/v/o")

    names: list[str] = []
    modules: list[LoRALinear] = []
    for layer_index, layer in enumerate(layers):
        attention = getattr(layer, "self_attn", None)
        if attention is None:
            raise TypeError(f"Qwen layer {layer_index} has no self_attn")
        for target in targets:
            base = getattr(attention, target, None)
            if not isinstance(base, nn.Linear):
                raise TypeError(
                    f"Qwen layer {layer_index} {target} is not an nn.Linear"
                )
            wrapped = LoRALinear(
                base,
                rank=int(rank),
                alpha=float(alpha),
                dropout=float(dropout),
            )
            setattr(attention, target, wrapped)
            modules.append(wrapped)
            names.append(f"model.layers.{layer_index}.self_attn.{target}")

    a_tensors = [module.lora_A for module in modules]
    b_tensors = [module.lora_B for module in modules]
    return LoRAInventory(
        rank=int(rank),
        alpha=float(alpha),
        dropout=float(dropout),
        targets=tuple(targets),
        module_names=tuple(names),
        parameter_count=sum(tensor.numel() for tensor in (*a_tensors, *b_tensors)),
        initial_a_sha256=_tensor_sequence_sha256(a_tensors),
        initial_b_sha256=_tensor_sequence_sha256(b_tensors),
    )


def lora_named_parameters(model: nn.Module) -> list[tuple[str, nn.Parameter]]:
    return [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if name.endswith(".lora_A") or name.endswith(".lora_B")
    ]


def lora_state_dict(model: nn.Module) -> dict[str, Tensor]:
    return {
        name: tensor
        for name, tensor in model.state_dict().items()
        if name.endswith(".lora_A") or name.endswith(".lora_B")
    }


def assert_fresh_lora(inventory: LoRAInventory, model: nn.Module) -> None:
    """Prove that B is still zero and A is the recorded fresh Kaiming draw."""
    named = lora_named_parameters(model)
    a_values = [value for name, value in named if name.endswith(".lora_A")]
    b_values = [value for name, value in named if name.endswith(".lora_B")]
    if _tensor_sequence_sha256(a_values) != inventory.initial_a_sha256:
        raise RuntimeError("LoRA A tensors do not match their fresh initialization")
    if _tensor_sequence_sha256(b_values) != inventory.initial_b_sha256:
        raise RuntimeError("LoRA B tensors do not match their fresh initialization")
    if any(torch.count_nonzero(value).item() for value in b_values):
        raise RuntimeError("Fresh LoRA B tensors must be exactly zero")


def merge_qwen_attention_lora(model: nn.Module) -> tuple[str, ...]:
    """Merge every native Qwen LoRA branch into its dense base projection."""
    decoder = model.get_decoder()
    layers = getattr(decoder, "layers", None)
    if layers is None:
        raise TypeError("Qwen decoder does not expose layers")
    merged: list[str] = []
    for layer_index, layer in enumerate(layers):
        attention = getattr(layer, "self_attn", None)
        if attention is None:
            raise TypeError(f"Qwen layer {layer_index} has no self_attn")
        for target in ("q_proj", "k_proj", "v_proj", "o_proj"):
            adapter = getattr(attention, target, None)
            if not isinstance(adapter, LoRALinear):
                raise TypeError(
                    f"Qwen layer {layer_index} {target} has no native LoRA branch"
                )
            base = adapter.base
            with torch.no_grad():
                update = adapter.lora_B.float() @ adapter.lora_A.float()
                merged_weight = base.weight.detach().float()
                merged_weight = merged_weight + update * adapter.scaling
                dense = nn.Linear(
                    base.in_features,
                    base.out_features,
                    bias=base.bias is not None,
                    device=base.weight.device,
                    dtype=base.weight.dtype,
                )
                dense.weight.copy_(merged_weight.to(dtype=base.weight.dtype))
                if base.bias is not None:
                    dense.bias.copy_(base.bias.detach())
            setattr(attention, target, dense)
            merged.append(f"model.layers.{layer_index}.self_attn.{target}")
    return tuple(merged)
