"""The 10M pool cache an exported model samples its profile prefixes from: checked, then described for the config."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from src.edit_regen.data.cache_utils import tokenizer_fingerprint
from src.edit_regen.hub.sources import PROFILE_CONDITIONED

POOL_SUBSETS = ("profiles", "mockaroo_profiles")
POOL_SPLITS = ("train", "validation")
POOL_SERIALIZATION = "plain-key-value-v2"


def same_tokenizer(first: tuple[str, str], second: tuple[str, str]) -> bool:
    """Whether two ``(repository, revision)`` tokenizers tokenize alike.

    Qwen3-4B ships Qwen3-0.6B's tokenizer byte for byte, so a pool tokenized
    for one is the other's too. Both are loaded and fingerprinted here, the
    one way the caches fingerprint a tokenizer, rather than trusting
    fingerprints recorded under other library versions; a tokenizer that
    cannot be loaded is not shown to be the same.
    """
    try:
        tokenizers = [AutoTokenizer.from_pretrained(repository, revision=revision) for repository, revision in (first, second)]
    except (OSError, ValueError):
        return False
    return tokenizer_fingerprint(tokenizers[0]) == tokenizer_fingerprint(tokenizers[1])


def _subset_rows(root: Path, subset: str, pooled_fields: tuple[str, ...]) -> dict[str, int]:
    """Rows per split of one subset, whose manifest must agree with the pool's and name the files ``ProfilePool`` opens."""
    subset_manifest = json.loads((root / subset / "manifest.json").read_text())
    if tuple(subset_manifest["profile_keys"]) != pooled_fields:
        raise ValueError(f"{subset} cache uses a different field vocabulary")
    rows = {}
    for split in POOL_SPLITS:
        entry = subset_manifest["splits"][split]
        if entry["filename"] != f"{split}.arrow":
            raise ValueError(f"{subset}/{split} is stored as {entry['filename']!r}; ProfilePool expects {split}.arrow")
        if not (root / subset / entry["filename"]).is_file():
            raise FileNotFoundError(root / subset / entry["filename"])
        rows[split] = int(entry["record_count"])
    return rows


def inspect_pool(
    pool_cache: str | Path, *, profile_fields: tuple[str, ...], qwen_repository: str, qwen_revision: str
) -> dict[str, Any]:
    """Check the pool cache ReGen will sample from and describe it for the config.

    The pool's ``input_ids`` are the profile prefixes verbatim, so the cache
    must have been rendered with the model's grammar, with a field vocabulary
    that opens the model's -- a mixture may append fields to the 10M pool's,
    whose profiles are then valid prefixes that state none of them -- and
    tokenized by the model's own tokenizer revision; ``ProfilePool`` then reads
    ``<path>/<subset>/<split>.arrow`` by convention, which the manifests confirm.
    """
    root = Path(pool_cache).resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    pooled_fields = tuple(manifest["profile_keys"])
    if profile_fields[: len(pooled_fields)] != pooled_fields:
        raise ValueError(f"{root} renders a field vocabulary that does not open the model's {profile_fields}")
    if manifest.get("profile_serialization") != POOL_SERIALIZATION:
        raise ValueError(f"{root} uses profile serialization {manifest.get('profile_serialization')!r}, not {POOL_SERIALIZATION!r}")
    pooled = (manifest.get("qwen_repository"), manifest.get("qwen_revision"))
    if pooled != (qwen_repository, qwen_revision) and not same_tokenizer(pooled, (qwen_repository, qwen_revision)):
        raise ValueError(
            f"{root} was tokenized by {pooled[0]}@{pooled[1]}, whose tokenizer is not the one of "
            f"the checkpoint's decoder {qwen_repository}@{qwen_revision}"
        )
    rows = {subset: _subset_rows(root, subset, pooled_fields) for subset in POOL_SUBSETS}
    return {
        "path": str(root),
        "algorithm": manifest["algorithm"],
        "profile_schema": manifest.get("profile_schema"),
        "profile_keys": list(pooled_fields),
        "profile_serialization": manifest["profile_serialization"],
        "qwen": {"repository": pooled[0], "revision": pooled[1]},
        "subsets": list(POOL_SUBSETS),
        "splits": list(POOL_SPLITS),
        "rows": rows,
        "total_rows": sum(sum(per_split.values()) for per_split in rows.values()),
    }


def pool_for(
    regen_metadata: dict[str, Any], pool_cache: str | Path, profile_fields: tuple[str, ...]
) -> dict[str, Any] | None:
    """The checked pool a conditioned checkpoint samples profiles from; an unconditioned one reads none."""
    if not PROFILE_CONDITIONED[regen_metadata["checkpoint_type"]]:
        return None
    return inspect_pool(
        pool_cache,
        profile_fields=profile_fields,
        qwen_repository=regen_metadata["base_model_name_or_path"],
        qwen_revision=regen_metadata["qwen_revision"],
    )


def describe_pool(pool: dict[str, Any] | None) -> str:
    return "no profile pool: unconditioned" if pool is None else f"profile pool: {pool['path']}, {pool['total_rows']} rows"
