"""Profile pairs as replacement documents: the warmup stage before ReGen proper.

One row pairs two 10M-pool profiles. The *source* profile, rendered as
``key: value; key: value`` text, is the document; the *target* profile is the
conditioning, and every source value is an edit span whose CTC target is the
target profile's value for that field. Key tokens are copy supervision. A run
on this cache trains the decoder LoRAs and ``frame_expand`` to write a
conditioned value into a span before the template documents ask it to also
find the span; nothing about the row contract differs from the natural and
template caches, so the same reader, collator, model and loss consume it.

Every target is a different profile: pair ``i`` of a split conditions on the
``i``-th profile of a seeded permutation of that split of the pool, so a split
of ``n`` pairs shows the head ``n`` distinct values per field to write. Sources
are uniform draws with replacement and may repeat; what the head reads from
the document is cheap to see twice, what it has to write is not.

Three rendering rules are load-bearing:

* The document uses the spaced ``plain-key-value-v1`` grammar. Qwen3's BPE
  merges the compact grammar's colon into the value (``given_name:Maria`` is
  ``':M' 'aria'``), which would pull the key's colon into every alphabetic edit
  span; with ``": "`` the value starts a token of its own (``':' ' Maria'``),
  and the space before a digit run costs its own token that stays a copy
  anchor (``':' ' ' '6' '9'``).
* The fields both profiles state are shuffled once per pair for the document,
  so a model cannot read a value's field off its position and has to read it
  off the key. The encoder is not shuffled: it reads the whole target profile
  in schema order and in the pool's compact grammar, exactly as the
  reconstruction stage trained it.
* A source that agrees with the target on any shared field is redrawn. ``sex``
  agrees on half of all random pairs, ``region`` and ``country`` on many more,
  and a span whose target equals its source rewards copying, the one thing
  this stage must not teach the replacement head.

A field whose target value needs more than ``upsample_factor`` CTC frames per
source token is dropped from both renderings and the pair is re-rendered; the
pair itself is dropped only when no field remains. Rejecting whole pairs
instead would discard a third of them at factor 2 (a one-token source name
against a three-token target name is common), and would bias what remains
toward short names, cities and postcodes.
"""

from __future__ import annotations

import json
import os
import random
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from tqdm.auto import tqdm
from transformers import AutoTokenizer

from src.edit_regen.config.arguments import (
    MODERNBERT_REPOSITORY,
    MODERNBERT_REVISION,
    QWEN_REPOSITORY,
    QWEN_REVISION,
)

from .cache_utils import (
    CACHE_MANIFEST_FILENAME,
    ArrowRows,
    atomic_cache_directory,
    tokenizer_fingerprint,
)
from .contracts import (
    PROFILE_GRAMMARS,
    PROFILE_SERIALIZATION,
    TEN_M_PROFILE_SCHEMA,
    ProfileGrammar,
)
from .natural import (
    NATURAL_SCHEMA_VERSION,
    CachedNaturalProfileDataset,
    Replacement,
    natural_arrow_schema,
    render_replacements,
    required_upsample_factor,
    tokenize_pair,
)
from .profiles.pool import (
    DEFAULT_SOURCE_ROOT,
    DEFAULT_SPLIT_SEED,
    DEFAULT_PROFILE_CACHE,
    DEFAULT_SUBSETS,
    DEFAULT_VALIDATION_SIZE,
    SPLITS,
    ProfilePool,
    bounded_imap,
    materialize_pool,
    profile_cache_manifests,
    require_profile_cache,
)
from .profiles.serialization import encoder_profile_ids
from .profiles.synthesis import (
    ANGLOPHONE_SUBSET,
    DEFAULT_ANGLOPHONE_PROFILES,
    DEFAULT_ANGLOPHONE_SEED,
    AnglophoneProfiles,
    anglophone_manifest,
    render_row_normalizer,
)

# The warmup's own CTC bound, which is the factor its profile-conditioned
# architecture carries; the template build's is ten and independent of it.
DEFAULT_UPSAMPLE_FACTOR = 2

WARMUP_ALGORITHM = "replacement-warmup-profile-pairs-v3"
# v2 paired a fresh source draw with a redrawn target, so a target could recur;
# its rows obey the same contract and stay loadable beside v3.
WARMUP_ALGORITHM_V2 = "replacement-warmup-profile-pairs-v2"
# One pair per train profile of the pool, near enough: the pool split holds
# ~14M profiles and every target is used once.
DEFAULT_TRAIN_PAIRS = 10_000_000
DEFAULT_VALIDATION_PAIRS = 10_000
DEFAULT_SEED = 20260913
DEFAULT_CHUNK_SIZE = 512
# Source draws per target before the pair is given up; acceptance is ~45% per
# draw on the 10M pool, so exhausting this is a target no profile differs from.
MAX_SOURCE_DRAWS = 64
DEFAULT_OUTPUT = "data/replacement_warmup/ten_m_pairs_v3"
DEFAULT_PRECOMPUTE_COMMAND = "bash bash_scripts/regen/precompute_replacement_warmup.bash"
# The document grammar: see the module docstring for why it is the spaced one.
DOCUMENT_GRAMMAR = PROFILE_GRAMMARS[PROFILE_SERIALIZATION]


def stated_fields(source: Mapping[str, Any], target: Mapping[str, Any],
                  keys: Sequence[str] = TEN_M_PROFILE_SCHEMA.keys) -> list[str]:
    """The schema fields both profiles state, in schema order.

    A value holding the field separator is treated as unstated: the encoder
    renderer refuses it, and the document could not be split back into fields.
    """
    def stated(value: Any) -> bool:
        return value not in (None, "") and DOCUMENT_GRAMMAR.field not in str(value)

    return [key for key in keys if stated(source.get(key)) and stated(target.get(key))]


def shared_values(source: Mapping[str, Any], target: Mapping[str, Any], keys: Sequence[str]) -> list[str]:
    """The fields of ``keys`` on which both profiles hold the same string."""
    return [key for key in keys if str(source[key]) == str(target[key])]


def target_order(size: int, split: str, seed: int) -> np.ndarray:
    """The split's profiles in the order the pairs condition on them.

    A seeded permutation of ``range(size)``: pair ``ordinal`` of the split
    takes the profile at position ``ordinal``, so ``n`` pairs use ``n``
    distinct targets and the same seed rebuilds the same pairing. The stream
    is the split's own, so changing the validation count never moves a train
    target.
    """
    return np.random.default_rng([int(seed), SPLITS.index(split)]).permutation(int(size))


def render_pair_documents(source: Mapping[str, Any], target: Mapping[str, Any],
                          keys: Sequence[str], grammar: ProfileGrammar = DOCUMENT_GRAMMAR):
    """Render both profiles over ``keys`` in that order; one edit span per field.

    The skeleton holds the keys and delimiters with a zero-length slot after
    each ``pair`` delimiter, and :func:`render_replacements` writes the source
    value into it on one side and the target value on the other, so the span
    bookkeeping is the one every replacement cache shares.
    """
    if not keys:
        raise ValueError("a pair needs at least one field to render")
    parts: list[str] = []
    replacements: list[Replacement] = []
    cursor = 0
    for key in keys:
        if parts:
            parts.append(grammar.field)
            cursor += len(grammar.field)
        parts.append(key + grammar.pair)
        cursor += len(key) + len(grammar.pair)
        replacements.append(Replacement(cursor, cursor, key, str(source[key]), str(target[key])))
    return render_replacements("".join(parts), replacements)


def _over_capacity(edits: Sequence[Mapping[str, Any]], upsample_factor: int) -> set[str]:
    """Fields whose replacement needs more frames per token than the model has.

    A merged span (``a+b``) names every field it covers, so all of them go.
    """
    over: set[str] = set()
    for edit in edits:
        if required_upsample_factor(edit) > upsample_factor:
            over.update(str(edit["pii_type"]).split("+"))
    return over


# --------------------------------------------------------------------------
# Worker side
# --------------------------------------------------------------------------

_WORKER: dict[str, Any] = {}


def open_pool(config: Mapping[str, Any]) -> ProfilePool:
    """The pool a worker config describes: materialized subsets plus generated rows."""
    anglophone = int(config["anglophone_profiles"])
    return ProfilePool(
        {subset: Path(path) for subset, path in config["pool_paths"].items()},
        validation_size=int(config["validation_size"]),
        split_seed=int(config["split_seed"]),
        generated={ANGLOPHONE_SUBSET: AnglophoneProfiles(
            anglophone, seed=int(config["anglophone_seed"]))} if anglophone else None,
    )


def _init_worker(config: Mapping[str, Any]) -> None:
    from src.edit_regen.models.regen import RegenTokenizer

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    qwen = RegenTokenizer.from_pretrained(QWEN_REPOSITORY, revision=QWEN_REVISION, use_fast=True)
    encoder = AutoTokenizer.from_pretrained(
        MODERNBERT_REPOSITORY, revision=MODERNBERT_REVISION, use_fast=True, padding_side="right"
    )
    pool = open_pool(config)
    seed = int(config["seed"])
    _WORKER.update(qwen=qwen, encoder=encoder, pool=pool, keys=tuple(config["keys"]), seed=seed,
                   targets={split: target_order(pool.split_size(split), split, seed) for split in SPLITS},
                   upsample_factor=int(config["upsample_factor"]))


def render_pair(split: str, ordinal: int, *, pool: ProfilePool, targets: Mapping[str, Sequence[int]],
                qwen, encoder, keys: Sequence[str], seed: int, upsample_factor: int,
                max_source_draws: int = MAX_SOURCE_DRAWS) -> tuple[dict[str, Any] | None, Counter]:
    """Look up the target, draw a source, shuffle, render and tokenize one pair.

    The target is ``pool.nth(split, targets[split][ordinal])``, the pair's own
    entry of the split's permutation; the source is redrawn until it states a
    field the target states and differs from it on every such field, so no
    edit span has its source as its target. ``None`` when the draws run out.
    The draws and the field order come from separate streams keyed by the pair
    id, so dropping an over-capacity field and re-rendering never changes which
    two profiles were paired, and the same seed rebuilds the same cache pair
    for pair.
    """
    counts: Counter = Counter()
    pair_id = f"{split}:{ordinal}"
    rng = random.Random(f"{seed}:{pair_id}")
    target_identity, target = pool.nth(split, targets[split][ordinal])
    for redraws in range(max_source_draws):
        source_identity, source = pool.sample(rng, split, (), exclude=target_identity)
        fields = stated_fields(source, target, keys)
        if fields and not shared_values(source, target, fields):
            break
    else:
        counts["skipped_no_distinct_source"] += 1
        return None, counts
    random.Random(f"{seed}:{pair_id}:order").shuffle(fields)
    while fields:
        source_text, target_text, char_spans = render_pair_documents(source, target, fields)
        try:
            pair = tokenize_pair(source_text, target_text, char_spans, qwen)
        except (ValueError, AssertionError):
            counts["skipped_token_alignment"] += 1
            return None, counts
        over = _over_capacity(pair["edit_spans"], upsample_factor)
        if not over:
            break
        for key in sorted(over):
            counts[f"skipped_field_{key}"] += 1
        fields = [key for key in fields if key not in over]
    else:
        counts["skipped_no_fields"] += 1
        return None, counts

    record = {
        "source_index": int(ordinal), "document_id": f"pair:{pair_id}",
        "input_profile_id": source_identity, "label_profile_id": target_identity,
        "length": pair["length"], "input_ids": pair["input_ids"], "labels": pair["labels"],
        "target_input_ids": pair["target_input_ids"],
        # The whole target profile in schema order and the pool's grammar, as
        # the encoder was trained on it; the shuffle is the document's alone.
        "encoder_input_ids": encoder_profile_ids(target, encoder, keys),
        "pii_positions": list(pair["pii_positions"].items()),
        "edit_spans": pair["edit_spans"], "char_spans": pair["char_spans"],
        "source_text": source_text, "target_text": target_text,
    }
    prefix = f"{split}/"
    counts[prefix + "pairs"] += 1
    counts[prefix + "source_redraws"] += redraws
    counts[prefix + "fields"] += len(fields)
    counts[prefix + "edit_spans"] += len(pair["edit_spans"])
    counts[prefix + "source_tokens"] += len(pair["input_ids"])
    counts[prefix + "target_tokens"] += len(pair["target_input_ids"])
    counts[prefix + f"source_profiles_{source_identity.split(':', 1)[0]}"] += 1
    counts[prefix + f"target_profiles_{target_identity.split(':', 1)[0]}"] += 1
    for edit in pair["edit_spans"]:
        counts[prefix + f"field_{edit['pii_type']}"] += 1
        if list(edit["target_ids"]) == pair["input_ids"][edit["source_start"]:edit["source_end"]]:
            counts[prefix + "unchanged_spans"] += 1
    return record, counts


def _render_chunk(payload: tuple[int, list[tuple[str, int]]]):
    chunk_index, items = payload
    records: dict[str, list[dict]] = {split: [] for split in SPLITS}
    counts: Counter = Counter()
    maxima: dict[str, dict[str, int]] = {split: {} for split in SPLITS}

    def bump(split: str, key: str, value: int) -> None:
        if value > maxima[split].get(key, 0):
            maxima[split][key] = value

    for split, ordinal in items:
        record, pair_counts = render_pair(
            split, ordinal, pool=_WORKER["pool"], targets=_WORKER["targets"], qwen=_WORKER["qwen"],
            encoder=_WORKER["encoder"], keys=_WORKER["keys"], seed=_WORKER["seed"],
            upsample_factor=_WORKER["upsample_factor"],
        )
        counts.update(pair_counts)
        if record is None:
            continue
        records[split].append(record)
        edits = record["edit_spans"]
        bump(split, "max_required_upsample_factor",
             max((required_upsample_factor(edit) for edit in edits), default=0))
        bump(split, "max_edit_spans", len(edits))
        bump(split, "max_source_tokens", len(record["input_ids"]))
        bump(split, "max_target_tokens", len(record["target_input_ids"]))
    return chunk_index, records, counts, maxima


# --------------------------------------------------------------------------
# Parent side
# --------------------------------------------------------------------------


def _iter_pair_chunks(pairs: Mapping[str, int], chunk_size: int) -> Iterator[tuple[int, list[tuple[str, int]]]]:
    """Yield ``(chunk_index, [(split, ordinal), ...])`` over both splits' ordinals."""
    chunk_index = 0
    for split in SPLITS:
        for start in range(0, int(pairs[split]), chunk_size):
            stop = min(start + chunk_size, int(pairs[split]))
            yield chunk_index, [(split, ordinal) for ordinal in range(start, stop)]
            chunk_index += 1


def build_replacement_warmup_cache(
    *,
    cache_path: str | Path,
    train_pairs: int = DEFAULT_TRAIN_PAIRS,
    validation_pairs: int = DEFAULT_VALIDATION_PAIRS,
    profile_root: str | Path = DEFAULT_SOURCE_ROOT,
    subsets: Sequence[str] = DEFAULT_SUBSETS,
    profile_cache: str | Path | None = DEFAULT_PROFILE_CACHE,
    validation_size: int = DEFAULT_VALIDATION_SIZE,
    split_seed: int = DEFAULT_SPLIT_SEED,
    seed: int = DEFAULT_SEED,
    anglophone_profiles: int = DEFAULT_ANGLOPHONE_PROFILES,
    anglophone_seed: int = DEFAULT_ANGLOPHONE_SEED,
    workers: int = 16,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    upsample_factor: int = DEFAULT_UPSAMPLE_FACTOR,
    force: bool = False,
    build_command: str = DEFAULT_PRECOMPUTE_COMMAND,
) -> dict[str, Any]:
    """Build the profile-pair warmup cache and publish it atomically."""
    from src.edit_regen.models.regen import RegenTokenizer

    if not subsets:
        raise ValueError("at least one profile subset is required")
    pairs = {"train": int(train_pairs), "validation": int(validation_pairs)}
    if any(count < 0 for count in pairs.values()) or not any(pairs.values()):
        raise ValueError("train_pairs and validation_pairs must be non-negative and not both zero")
    if int(chunk_size) <= 0:
        raise ValueError("chunk_size must be positive")
    if isinstance(upsample_factor, bool) or int(upsample_factor) < 1:
        raise ValueError("upsample_factor must be a positive integer")
    if int(anglophone_profiles) < 0:
        raise ValueError("anglophone_profiles must be non-negative (0 draws none)")
    require_profile_cache(None if profile_cache is None else Path(profile_cache), subsets)
    profile_root = Path(profile_root).resolve()
    destination = Path(cache_path).resolve()
    schema = TEN_M_PROFILE_SCHEMA
    workers = max(1, int(workers))

    qwen = RegenTokenizer.from_pretrained(QWEN_REPOSITORY, revision=QWEN_REVISION, use_fast=True)
    encoder = AutoTokenizer.from_pretrained(
        MODERNBERT_REPOSITORY, revision=MODERNBERT_REVISION, use_fast=True, padding_side="right"
    )
    arrow_schema = natural_arrow_schema()
    started = time.monotonic()

    with atomic_cache_directory(destination, force=force) as staging, \
            tempfile.TemporaryDirectory(prefix=".pool-", dir=destination.parent) as pool_dir:
        print("Materializing the profile pool for random access ...", flush=True)
        pool = materialize_pool(profile_root, subsets, Path(pool_dir), schema.keys)
        cache_manifests = profile_cache_manifests(
            None if profile_cache is None else Path(profile_cache), subsets,
            validation_size=int(validation_size), split_seed=int(split_seed),
            record_counts={subset: entry["record_count"] for subset, entry in pool.items()},
        )
        worker_config = {
            "pool_paths": {subset: str(entry["path"]) for subset, entry in pool.items()},
            "keys": list(schema.keys), "validation_size": int(validation_size),
            "split_seed": int(split_seed), "seed": int(seed),
            "upsample_factor": int(upsample_factor),
            "anglophone_profiles": int(anglophone_profiles),
            "anglophone_seed": int(anglophone_seed),
        }
        # Every pair conditions on its own profile, so a split cannot ask for
        # more pairs than the pool split has profiles.
        split_sizes = {split: open_pool(worker_config).split_size(split) for split in SPLITS}
        for split in SPLITS:
            if pairs[split] > split_sizes[split]:
                raise ValueError(
                    f"{split}_pairs {pairs[split]:,} exceeds the {split_sizes[split]:,} {split} profiles "
                    f"of the pool, and every pair conditions on a distinct target"
                )
        counts: Counter = Counter()
        maxima: dict[str, dict[str, int]] = {split: {} for split in SPLITS}
        written = {split: 0 for split in SPLITS}
        sinks = {split: pa.OSFile(str(staging / f"{split}.arrow"), "wb") for split in SPLITS}
        writers = {split: pa.ipc.new_stream(sinks[split], arrow_schema) for split in SPLITS}
        bar = tqdm(total=sum(pairs.values()), desc="rendering pairs", unit="pair", unit_scale=True,
                   smoothing=0.05, mininterval=2.0, dynamic_ncols=True, file=sys.stderr)

        def consume(results) -> None:
            expected_chunk = 0
            for chunk_index, records, chunk_counts, chunk_maxima in results:
                if chunk_index != expected_chunk:
                    raise RuntimeError(f"Results out of order: expected chunk {expected_chunk}, got {chunk_index}")
                expected_chunk += 1
                counts.update(chunk_counts)
                for split in SPLITS:
                    for key, value in chunk_maxima[split].items():
                        maxima[split][key] = max(maxima[split].get(key, 0), value)
                    if records[split]:
                        writers[split].write_batch(pa.RecordBatch.from_pylist(records[split], schema=arrow_schema))
                        written[split] += len(records[split])
                bar.update(sum(len(records[split]) for split in SPLITS)
                           + chunk_counts["skipped_no_fields"] + chunk_counts["skipped_token_alignment"]
                           + chunk_counts["skipped_no_distinct_source"])

        chunks = _iter_pair_chunks(pairs, int(chunk_size))
        try:
            with bar:
                if workers == 1:
                    _init_worker(worker_config)
                    consume(map(_render_chunk, chunks))
                else:
                    process_pool = get_context("spawn").Pool(
                        processes=workers, initializer=_init_worker, initargs=(worker_config,)
                    )
                    try:
                        consume(bounded_imap(process_pool, _render_chunk, chunks, window=workers * 2))
                    except BaseException:
                        process_pool.terminate()
                        raise
                    else:
                        process_pool.close()
                    finally:
                        process_pool.join()
        finally:
            for split in SPLITS:
                writers[split].close()
                sinks[split].close()

        distinct = {}
        for split in SPLITS:
            rows = ArrowRows(staging / f"{split}.arrow")
            if len(rows) != written[split]:
                raise RuntimeError(f"{split}: Arrow row count changed after reopening")
            distinct[split] = {
                "distinct_targets": int(pc.count_distinct(rows._table["label_profile_id"]).as_py()),
                "distinct_sources": int(pc.count_distinct(rows._table["input_profile_id"]).as_py()),
            }
            if distinct[split]["distinct_targets"] != written[split]:
                raise RuntimeError(
                    f"{split}: {distinct[split]['distinct_targets']:,} distinct targets over "
                    f"{written[split]:,} pairs; every pair must condition on its own profile"
                )

        statistics = {
            split: {
                **{key[len(split) + 1:]: int(value) for key, value in sorted(counts.items())
                   if key.startswith(f"{split}/")},
                **maxima[split],
                **distinct[split],
            }
            for split in SPLITS
        }
        manifest = {
            "complete": True,
            "schema_version": NATURAL_SCHEMA_VERSION,
            "algorithm": WARMUP_ALGORITHM,
            "build_command": build_command,
            "split_counts": dict(written),
            "requested_pairs": pairs,
            "seed": int(seed),
            "qwen_repository": QWEN_REPOSITORY,
            "qwen_revision": QWEN_REVISION,
            "qwen_tokenizer_fingerprint": tokenizer_fingerprint(qwen),
            "encoder_repository": MODERNBERT_REPOSITORY,
            "encoder_revision": MODERNBERT_REVISION,
            "encoder_tokenizer_fingerprint": tokenizer_fingerprint(encoder),
            "profile_schema": schema.name,
            "profile_keys": list(schema.keys),
            "document_serialization": DOCUMENT_GRAMMAR.name,
            "encoder_serialization": schema.serialization,
            "pair_id": "<split>:<ordinal>; validation pairs use the pool's held-out split only",
            "source_index": "the pair's ordinal within its split, its position in the target permutation",
            "field_policy": (
                "every field of the schema both profiles state, minus fields whose target "
                "needs more than upsample_factor CTC frames per source token "
                "(skipped.field_<key>, dropped from both renderings); a pair with no field "
                "left is dropped (skipped.no_fields)"
            ),
            "field_order_policy": (
                "one permutation per pair, from its own seeded stream, for the document (source "
                "string and its target values); the encoder reads the whole target profile in "
                "schema order"
            ),
            "profiles": {
                "root": str(profile_root),
                "validation_size": int(validation_size),
                "split_seed": int(split_seed),
                "subsets": {
                    **{subset: {"record_count": entry["record_count"], "shards": entry["shards"],
                                "row_normalizer": render_row_normalizer(subset)[0]}
                       for subset, entry in pool.items()},
                    **({ANGLOPHONE_SUBSET: anglophone_manifest(
                        AnglophoneProfiles(int(anglophone_profiles), seed=int(anglophone_seed)))}
                       if anglophone_profiles else {}),
                },
                "cache_manifests": cache_manifests,
            },
            "profile_sampling": (
                "every target is a different profile: pair <ordinal> of a split conditions on "
                "element <ordinal> of a seeded permutation (numpy default_rng([seed, split "
                "index])) of that pool split's profiles, subsets in name order "
                "(profile_split_sizes); the source is a uniform draw with replacement over the "
                "same split, redrawn (statistics.<split>.source_redraws) until it is a distinct "
                "identity that states a field the target states and differs from it on every "
                "shared field, so no edit span has its source as its target; a target with no "
                "such source in max_source_draws draws is dropped (skipped.no_distinct_source)"
            ),
            "profile_split_sizes": split_sizes,
            "max_source_draws": MAX_SOURCE_DRAWS,
            "upsampling": {
                "factor": int(upsample_factor),
                "policy": (
                    "a field whose replacement needs more than factor CTC frames per source "
                    "token is dropped from the pair (skipped.field_<key>); the pair is kept"
                ),
            },
            "skipped": {key[len("skipped_"):]: int(value) for key, value in sorted(counts.items())
                        if key.startswith("skipped_")},
            "statistics": statistics,
            "upsample_factor": int(upsample_factor),
            "max_required_upsample_factor": max(
                (maxima[split].get("max_required_upsample_factor", 0) for split in SPLITS), default=0
            ),
        }
        (staging / CACHE_MANIFEST_FILENAME).write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    total = sum(written.values())
    skipped_pairs = sum(value for key, value in manifest["skipped"].items() if not key.startswith("field_"))
    elapsed = time.monotonic() - started
    print(
        f"{total:,} pairs ({written['train']:,} train / {written['validation']:,} validation), "
        f"{skipped_pairs:,} pairs skipped, in {elapsed / 60:.1f} min -> {destination}",
        flush=True,
    )
    return manifest


class CachedReplacementWarmupDataset(CachedNaturalProfileDataset):
    """The natural reader over a profile-pair warmup cache."""

    algorithm = WARMUP_ALGORITHM
    readable_algorithms = (WARMUP_ALGORITHM_V2, WARMUP_ALGORITHM)

    def __init__(self, *args, precompute_command: str = DEFAULT_PRECOMPUTE_COMMAND, **kwargs):
        self.precompute_command = precompute_command
        super().__init__(*args, **kwargs)

    def _fail(self, message):
        raise RuntimeError(
            f"Replacement warmup cache at {self.cache_path}: {message}. Build it with:\n  {self.precompute_command}"
        )


__all__ = [
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_OUTPUT",
    "DEFAULT_PRECOMPUTE_COMMAND",
    "DEFAULT_SEED",
    "DEFAULT_TRAIN_PAIRS",
    "DEFAULT_VALIDATION_PAIRS",
    "DOCUMENT_GRAMMAR",
    "MAX_SOURCE_DRAWS",
    "WARMUP_ALGORITHM",
    "WARMUP_ALGORITHM_V2",
    "CachedReplacementWarmupDataset",
    "build_replacement_warmup_cache",
    "open_pool",
    "render_pair",
    "render_pair_documents",
    "shared_values",
    "stated_fields",
    "target_order",
]
