"""One-GPU Slurm preflight for the pinned Qwen/ReGen stack."""

from __future__ import annotations

import os

import torch

from src.edit_regen import models
from src.edit_regen.config import args_from_config, compose_config
from src.edit_regen.runtime import in_slurm_job, set_seed


def main() -> None:
    if not in_slurm_job():
        raise RuntimeError("GPU preflight must run inside Slurm")
    if torch.__version__.split("+", 1)[0] != "2.13.0":
        raise RuntimeError(f"Expected torch 2.13.0, got {torch.__version__}")
    if torch.version.cuda != "12.6":
        raise RuntimeError(f"Expected CUDA wheel runtime 12.6, got {torch.version.cuda}")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one visible CUDA GPU")
    node_name = os.environ.get("SLURMD_NODENAME")
    if node_name != "sprint4":
        raise RuntimeError(f"Expected sprint4, got {node_name!r}")
    device_name = torch.cuda.get_device_name(0)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Visible GPU does not support BF16")

    set_seed(2137)
    overrides = [
        item
        for item in os.environ.get(
            "REGEN_CONFIG_OVERRIDES", "dataset/privasis_synthetic=smoke"
        ).splitlines()
        if item
    ]
    overrides.extend(
        (
            "recipe.bf16=true",
            "recipe.fp16=false",
            "recipe.output_dir=models/preflight",
            "recipe.report_to=none",
        )
    )
    config = compose_config(overrides=overrides)
    model_args, _, training_args = args_from_config(config)
    model, tokenizer = models.load_model_and_tokenizer(model_args, training_args)
    model.to(torch.device("cuda"))
    model.train()
    encoded = tokenizer(
        "A short private record for the ReGen preflight.", return_tensors="pt"
    ).to("cuda")
    labels = torch.full_like(encoded["input_ids"], tokenizer.copy_token_id)
    labels[0, -1] = encoded["input_ids"][0, -1]
    output = model(
        input_ids=encoded["input_ids"],
        attention_mask=encoded.get("attention_mask"),
        labels=labels,
    )
    loss = output.copy_loss + output.edit_loss + output.token_loss
    if not torch.isfinite(loss):
        raise RuntimeError(f"Non-finite preflight loss: {loss.item()}")
    loss.backward()
    if model.copy_gate.weight.grad is None:
        raise RuntimeError("Backward pass did not reach the ReGen copy gate")
    print(
        "PREFLIGHT_OK",
        f"torch={torch.__version__}",
        f"cuda={torch.version.cuda}",
        f"node={node_name}",
        f"gpu={device_name}",
        f"bf16={torch.cuda.is_bf16_supported()}",
        f"loss={loss.item():.6f}",
    )


if __name__ == "__main__":
    main()
