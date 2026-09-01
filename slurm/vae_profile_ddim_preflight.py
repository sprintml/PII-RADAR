"""One-GPU Slurm integration preflight for posterior-space profile DDIM."""

from __future__ import annotations

import os

import torch

from src.edit_regen.config import (
    args_from_config,
    compose_config,
    profile_ddim_config_from_config,
)
from src.edit_regen.data import DataMode, build_data_bundle
from src.edit_regen.models.factory import load_model_and_tokenizer
from src.edit_regen.models.vae_profile_ddim import load_vae_monitor_decoder
from src.edit_regen.runtime import in_slurm_job


def main() -> None:
    if not in_slurm_job():
        raise RuntimeError("DDIM GPU preflight must run inside Slurm")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("DDIM preflight requires exactly one visible GPU")
    config = compose_config(
        overrides=(
            "stack=vae_profile_ddim",
            "dataset.num_samples=1",
            "dataset.eval_num_samples=1",
            "recipe.global_train_batch_size=1",
            "recipe.per_device_train_batch_size=1",
            "recipe.per_device_eval_batch_size=1",
            "recipe.report_to=none",
            "recipe.dataloader_num_workers=0",
            "recipe.dataloader_persistent_workers=false",
            "profile_ddim.model_width=16",
            "profile_ddim.depth=1",
            "profile_ddim.timestep_embedding_dim=8",
            "profile_ddim.ddim_sampling_steps=2",
        )
    )
    model_args, data_args, training_args = args_from_config(config)
    model, tokenizer = load_model_and_tokenizer(
        model_args,
        training_args,
        profile_ddim_config=profile_ddim_config_from_config(config),
    )
    if sorted(name for name, _ in model.named_children()) != [
        "denoiser",
        "encoder",
        "posterior",
    ]:
        raise RuntimeError("Ordinary DDIM construction loaded unexpected components")
    model = model.to("cuda").train()
    bundle = build_data_bundle(
        data_args,
        tokenizer,
        mode=DataMode.VAE_PROFILE_DDIM,
        encoder_tokenizer=tokenizer,
    )
    batch = {
        key: value.to("cuda") if isinstance(value, torch.Tensor) else value
        for key, value in bundle.collator([bundle.dataset[0]]).items()
    }
    outputs = model(**batch)
    if not torch.isfinite(outputs.loss):
        raise RuntimeError("DDIM preflight loss is non-finite")
    outputs.loss.backward()
    if any(parameter.grad is not None for parameter in model.encoder.parameters()):
        raise RuntimeError("Backward reached the frozen VAE encoder")
    if any(parameter.grad is not None for parameter in model.posterior.parameters()):
        raise RuntimeError("Backward reached the frozen VAE posterior")
    if not any(parameter.grad is not None for parameter in model.denoiser.parameters()):
        raise RuntimeError("Backward did not reach the DDIM denoiser")
    initial_noise = torch.zeros(1, model.ddim_config.latent_dim, device="cuda")
    sampled = model.sample(
        batch["layout_value_token_counts"],
        batch["qwen_total_lengths"],
        initial_noise=initial_noise,
    )
    monitor, _ = load_vae_monitor_decoder(
        model.source_vae_path,
        device="cuda",
        cache_dir=training_args.cache_dir,
    )
    if any("encoder" in name for name, _ in monitor.named_modules()):
        raise RuntimeError("Rank-zero monitor constructed a second encoder")
    decoded = monitor.decode_prior(sampled, batch["qwen_total_lengths"])
    expected_length = int(batch["qwen_total_lengths"].item()) + 1
    if decoded.logits.shape[:2] != (1, expected_length):
        raise RuntimeError(f"Unexpected monitor logits shape: {decoded.logits.shape}")
    print(
        "VAE_PROFILE_DDIM_PREFLIGHT_OK",
        f"job={os.environ.get('SLURM_JOB_ID')}",
        f"gpu={torch.cuda.get_device_name(0)}",
        f"loss={float(outputs.loss):.6f}",
        f"source={model.source_vae_sha256}",
    )


if __name__ == "__main__":
    main()
