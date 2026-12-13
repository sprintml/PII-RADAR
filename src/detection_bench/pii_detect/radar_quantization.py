"""Weight-only quantization of a loaded PII-RADAR export's frozen decoder, for GPUs its bf16 weights do not fit.

Only the decoder's ``nn.Linear`` projections (attention and MLP, the base weight under the export's ``LoRALinear``)
are quantized. The embedding (the tied LM head the CTC decode reads), the LoRA adapters, the copy gate and
``frame_expand`` keep their trained dtype, so every trained tensor is untouched and only the stock Qwen3 matmuls
run from quantized weights. Both schemes dequantize inside the matmul, so they cut memory, not compute: on
``PII-RADAR-qwen3_4b_full`` (2026-10-23) ``int8`` halves the resident weights (7.8 -> 4.4 GiB) and flips 3 gate
decisions per 10k tokens against bf16, ``nf4`` quarters them (2.8 GiB) and flips 30 per 10k; neither is faster
than bf16, both run 5-15 % slower.

The layers are quantized one at a time as each is moved to the device, so the peak is the quantized model and
never the bf16 one: a 12 GB card loads the 4B export with room for a batch.
"""

from __future__ import annotations

import logging

import torch
from torch import nn
from torch.nn import functional as F

logger = logging.getLogger(__name__)

INT8 = "int8"
NF4 = "nf4"
QUANTIZATIONS: tuple[str, ...] = (INT8, NF4)
# Where a Qwen3 decoder layer keeps its projections; every nn.Linear under these is quantized.
PROJECTION_PARENTS: tuple[str, ...] = ("self_attn", "mlp")
# What the export's LoRALinear carries beside the base weight; copied onto the NF4 replacement verbatim.
LORA_ATTRIBUTES: tuple[str, ...] = ("lora_A", "lora_B", "scaling")
GIB = 1024**3


def _decoder_layers(model: nn.Module) -> nn.ModuleList:
    """The Qwen3 decoder layers of a loaded PII-RADAR export (``model.model.layers``)."""
    layers = getattr(getattr(model, "model", None), "layers", None)
    if not isinstance(layers, nn.ModuleList):
        raise TypeError(f"{type(model).__name__} carries no decoder layers to quantize (expected model.model.layers)")
    return layers


def _is_linear(module: nn.Module, _name: str = "") -> bool:
    return isinstance(module, nn.Linear)


class NF4Linear(nn.Module):
    """A bitsandbytes NF4 base linear plus the LoRA branch of the layer it replaces, when it carried one.

    The base matmul reproduces ``bnb.nn.Linear4bit`` (NF4 weights, bf16 compute); the adapter path is the export's
    own ``LoRALinear.forward`` arithmetic, so a quantized layer differs from the bf16 one only in the base weight.
    """

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        import bitsandbytes as bnb

        self.base = bnb.nn.Linear4bit(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            compute_dtype=torch.bfloat16,
            quant_type="nf4",
        )
        # Params4bit quantizes when the module is moved to a CUDA device, which the caller does right after.
        self.base.weight = bnb.nn.Params4bit(linear.weight.data.contiguous(), requires_grad=False, quant_type="nf4")
        if linear.bias is not None:
            self.base.bias = nn.Parameter(linear.bias.data, requires_grad=False)
        self.has_lora = all(hasattr(linear, name) for name in LORA_ATTRIBUTES)
        if self.has_lora:
            self.lora_A = linear.lora_A
            self.lora_B = linear.lora_B
            self.scaling = float(linear.scaling)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        base_output = self.base(inputs)
        if not self.has_lora:
            return base_output
        update = F.linear(F.linear(inputs, self.lora_A.to(dtype=inputs.dtype)), self.lora_B.to(dtype=inputs.dtype))
        return base_output + (update * self.scaling).to(dtype=base_output.dtype)


def _quantize_layer_int8(layer: nn.Module, device: torch.device) -> None:
    """torchao per-channel int8 weights on every nn.Linear of ``layer``; a LoRALinear keeps its adapters."""
    from torchao.quantization import int8_weight_only, quantize_

    layer.to(device)
    quantize_(layer, int8_weight_only(), filter_fn=_is_linear, device=device)


def _quantize_layer_nf4(layer: nn.Module, device: torch.device) -> None:
    """Replace every projection of ``layer`` with an NF4Linear, quantized on the way to ``device``."""
    for parent_name in PROJECTION_PARENTS:
        parent = getattr(layer, parent_name)
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear):
                setattr(parent, name, NF4Linear(child).to(device))
    layer.to(device)


def quantize_decoder(model: nn.Module, quantization: str, device: torch.device) -> None:
    """Quantize the decoder of a loaded PII-RADAR export in place, layer by layer onto ``device``.

    ``quantization`` is one of :data:`QUANTIZATIONS`. The rest of the model (embedding, gate, ``frame_expand``)
    is left where ``from_pretrained`` put it; the caller moves it with ``model.to(device)`` afterwards.
    """
    if quantization not in QUANTIZATIONS:
        raise ValueError(f"quantization must be one of {QUANTIZATIONS}, got {quantization!r}")
    if device.type != "cuda":
        raise ValueError(f"{quantization} quantization needs a CUDA device, got {device}")
    quantize_layer = _quantize_layer_int8 if quantization == INT8 else _quantize_layer_nf4
    layers = _decoder_layers(model)
    with torch.no_grad():
        for layer in layers:
            quantize_layer(layer, device)
    logger.info(
        "quantized %d decoder layers to %s: %.2f GiB resident on %s",
        len(layers), quantization, torch.cuda.memory_allocated(device) / GIB, device,
    )
