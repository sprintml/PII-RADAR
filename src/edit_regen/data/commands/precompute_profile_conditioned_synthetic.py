"""Build profile-conditioned ReGen caches from existing aligned story rows."""

from __future__ import annotations

from pathlib import Path

import hydra
from omegaconf import DictConfig
from transformers import AutoTokenizer

from src.edit_regen.config import (
    args_from_config,
    profile_encoder_config_from_config,
)
from src.edit_regen.models.regen import RegenTokenizer

from ..factory import resolve_single_task
from ..synthetic.conditioned import build_profile_conditioned_cache


_CONFIG_PATH = str(Path(__file__).resolve().parents[4] / "config" / "run")


def precompute(config: DictConfig) -> None:
    model_args, data_args, training_args = args_from_config(config)
    configured = resolve_single_task(
        data_args,
        required=("source_cache_path", "cache_path", "profiles_path"),
        purpose="Conditioned cache preprocessing",
    )
    task = configured.config
    options = config.precompute_profile_conditioned
    destination = Path(task["cache_path"])
    if destination.exists() and not options.force:
        raise FileExistsError(
            f"Cache path already exists: {destination}. Pass force=true to rebuild."
        )

    qwen = RegenTokenizer.from_pretrained(
        model_args.model_name_or_path,
        revision=model_args.revision,
        cache_dir=training_args.cache_dir,
        padding_side="left",
        use_fast=True,
    )
    if qwen.pad_token_id is None:
        qwen.pad_token_id = qwen.eos_token_id
    encoder_config = profile_encoder_config_from_config(config)
    encoder = AutoTokenizer.from_pretrained(
        encoder_config.repository,
        revision=encoder_config.revision,
        cache_dir=training_args.cache_dir,
        padding_side="right",
        use_fast=True,
    )
    manifest = build_profile_conditioned_cache(
        source_cache_path=task["source_cache_path"],
        cache_path=task["cache_path"],
        profiles_path=task["profiles_path"],
        qwen_tokenizer=qwen,
        encoder_tokenizer=encoder,
        tokenizer_batch_size=int(options.tokenizer_batch_size),
        force=bool(options.force),
    )
    print(f"Cached {manifest['record_count']} profile-conditioned ReGen rows")


@hydra.main(
    version_base="1.3",
    config_path=_CONFIG_PATH,
    config_name="dataset/privasis_profile_conditioned/precompute",
)
def main(config: DictConfig) -> None:
    precompute(config)


if __name__ == "__main__":
    main()
