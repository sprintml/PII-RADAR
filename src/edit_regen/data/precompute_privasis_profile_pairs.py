"""Build the pinned ModernBERT/Qwen paired campaign cache."""

from __future__ import annotations

import argparse

from transformers import AutoTokenizer

from src.edit_regen.config.arguments import (
    MODERNBERT_REPOSITORY,
    MODERNBERT_REVISION,
)

from .privasis_profile_pairs import (
    QWEN_REPOSITORY,
    QWEN_REVISION,
    build_paired_profile_cache,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--qwen-cache",
        default="data/Privasis-Zero/cache/regen_qwen3_0.6B/profiles",
    )
    parser.add_argument(
        "--output",
        default="data/Privasis-Zero/cache/modernbert_qwen3_0.6B/profile_pairs_v1",
    )
    parser.add_argument("--max-records-per-split", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    qwen = AutoTokenizer.from_pretrained(
        QWEN_REPOSITORY,
        revision=QWEN_REVISION,
        use_fast=True,
        padding_side="left",
    )
    if qwen.pad_token_id is None:
        qwen.pad_token_id = qwen.eos_token_id
    encoder = AutoTokenizer.from_pretrained(
        MODERNBERT_REPOSITORY,
        revision=MODERNBERT_REVISION,
        use_fast=True,
        padding_side="right",
    )
    manifest = build_paired_profile_cache(
        qwen_cache_path=args.qwen_cache,
        cache_path=args.output,
        qwen_tokenizer=qwen,
        encoder_tokenizer=encoder,
        tokenizer_batch_size=args.batch_size,
        max_records_per_split=args.max_records_per_split,
        force=args.force,
    )
    print(
        f"Wrote {manifest['splits']['train']['record_count']} train and "
        f"{manifest['splits']['validation']['record_count']} validation pairs "
        f"to {args.output}"
    )


if __name__ == "__main__":
    main()
