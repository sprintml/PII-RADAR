"""Placeholder templates paired with independently sampled 10M profiles.

The OpenPII and Privasis-Zero template corpora carry ``<TYPE>`` placeholders
where the upstream annotation found PII. One template becomes one training row:
the *subject* persona's placeholders take the source profile's values in the
input document and the target profile's values in the target document, so
each row is a real edit with its own variable-length replacements. Every other
placeholder -- third-party personas, and the types the 10M schema has no field
for -- takes its original template value in both documents, which is copy
supervision: PII that is not the subject's stays.

``single_persona`` builds the variant of the same corpus that keeps only the
templates annotating nobody but the subject, so every placeholder in the
document is an edit and no third-party PII is present to copy.
``ignore_personas`` builds the variant that reads the whole document as one
person's: every mapped placeholder is an edit, so the personas a template tells
apart share the source profile's values in the input and the target profile's
in the target.

Templates are rendered whole: no excerpting, windowing or text-length cap.
Two documents are rejected rather than kept: one whose replacement, in any
field, needs more than ``upsample_factor`` CTC frames per source token (the
model decodes a replacement from the frames its own span expands into), and
one that would not fit Qwen3's 40,960 positions.

Rows share the natural cache's Arrow layout and reader
(:mod:`src.edit_regen.data.natural`); only the manifest algorithm differs.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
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
    read_json,
    source_identity,
    tokenizer_fingerprint,
)
from .contracts import TEN_M_PROFILE_SCHEMA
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
    DEFAULT_SUBSETS,
    DEFAULT_VALIDATION_SIZE,
    IDENTITY_COLUMN,
    ROW_NORMALIZERS,
    bounded_imap,
    require_source_columns,
    subset_shards,
    validation_flags,
)
from .profiles.serialization import render_profile

TEMPLATE_ALGORITHM = "template-profile-independent-spans-v2"
DEFAULT_TEMPLATES_ROOT = "/storage4/scronion/dataset_templates"
DEFAULT_TEMPLATE_SOURCES = ("openpii", "privasis")
DEFAULT_LANGUAGE = "en"
DEFAULT_VALIDATION_PERCENT = 1
DEFAULT_SEED = 20260910
DEFAULT_CHUNK_SIZE = 256
# The model reads each document once, one position per source token, and
# decodes a replacement from the upsample_factor CTC frames each of its span's
# tokens expands into. A document whose replacement in any field needs a larger
# factor than this is rejected (skipped.replacement_too_long), so the cache
# loads at model.architecture.upsample_factor equal to it.
DEFAULT_UPSAMPLE_FACTOR = 2
# Qwen3 has 40,960 positions; the profile prefix takes a few of them. A document
# longer than this is dropped (skipped.document_too_long) rather than aborting a
# run hours in. No real template comes close. 0 disables.
DEFAULT_MAX_DOCUMENT_TOKENS = 40_000
DEFAULT_PROFILE_CACHE = (
    "data/10M_profiles/cache/"
    "10M_profiles_modernbert_enc_qwen3_0.6B_dec_profile_reconstruction"
)
TEMPLATE_COLUMNS = ("source_id", "row_idx", "language", "possible_leak",
                    "template", "spans", "kept_pii")
SPLITS = ("train", "validation")

# OpenPII numbers personas from 1 in order of appearance; Privasis marks the
# record's subject 1 and everyone else 0. Persona 1 is therefore "the person
# this document is about" in both corpora.
SUBJECT_PERSONA = 1

# Placeholder type -> the value rendered from a profile. Plain entries are 10M
# fields; `name` and `full_address` are compositions (COMPOSED_FIELDS). Types
# absent here (ADDRESS_BUILDINGNUM alone, DATE without a birth cue) keep their
# template value.
SPAN_FIELDS: dict[str, str] = {
    "FULL_NAME": "name",
    "GIVEN_NAME": "given_name",
    "SURNAME": "last_name",
    "EMAIL": "email",
    "PHONE": "phone_number",
    "ADDRESS": "full_address",
    # The pool's `address` is `street, number` / `number street`, i.e. exactly
    # a street placeholder, or a building number and street merged (below).
    "ADDRESS_STREET": "address",
    "ADDRESS_CITY": "city",
    "ADDRESS_STATE": "state",
    "ADDRESS_ZIPCODE": "postcode",
    "ADDRESS_COUNTRY": "country",
    "DOB": "date_of_birth",
    "CREDIT_CARD": "credit_card_number",
    "DRIVER_LICENSE": "driver_license",
    "TAX_ID": "tax_id",
    "NATIONAL_ID": "national_id",
    "PASSPORT": "passport",
}
# Verbatim (`kept_pii`) labels the 10M schema does have a field for.
KEPT_FIELDS: dict[str, str] = {"AGE": "age", "SEX": "sex", "IP_ADDRESS": "ip_address"}
# Composed values and the fields they require. `full_address` follows the
# pool's own `street, number, postcode, city, country` template minus what the
# row lacks; postcode is optional because Mockaroo rows often have none.
COMPOSED_FIELDS: dict[str, tuple[str, ...]] = {
    "name": ("given_name", "last_name"),
    "full_address": ("address", "city", "country"),
}
# OpenPII labels birth dates DATE like any other date; a DATE is a birth date
# only when the text right before it says so.
BIRTH_CUE = re.compile(r"(?i)\b(?:birth|born|dob|d\.o\.b\.?|birthday|birthdate)")
BIRTH_CUE_WINDOW = 40
# What may sit between a building number and a street for the two to be one
# address: whitespace, a comma, `#`, `No.`.
ADDRESS_PART_GAP = re.compile(r"^[\s,  ]*(?:#|No\.?)?[\s  ]*$", re.I)
ADDRESS_PARTS = frozenset({"ADDRESS_BUILDINGNUM", "ADDRESS_STREET"})


@dataclass(frozen=True)
class Slot:
    """One subject span to fill from a profile, in filled-template coordinates."""

    start: int
    end: int
    pii_type: str
    original: str


def required_fields(pii_type: str) -> tuple[str, ...]:
    return COMPOSED_FIELDS.get(pii_type, (pii_type,))


def _recase(value: str, like: str) -> str:
    if like.isupper():
        return value.upper()
    if like[:1].isupper():
        return value[:1].upper() + value[1:]
    return value


def slot_value(profile: Mapping[str, Any], slot: Slot) -> str:
    """Render the profile's value for a slot, matching the template's surface form."""
    if slot.pii_type == "name":
        return f"{profile['given_name']} {profile['last_name']}"
    if slot.pii_type == "full_address":
        return ", ".join(
            str(profile[key])
            for key in ("address", "postcode", "city", "country")
            if profile.get(key) not in (None, "")
        )
    value = str(profile[slot.pii_type])
    if slot.pii_type == "sex":
        if len(slot.original) == 1:
            # OpenPII writes `M` / `F` / `O`; pool values are words.
            letter = {"male": "M", "female": "F"}.get(value.lower(), "O")
            return letter if slot.original.isupper() else letter.lower()
        return _recase(value, slot.original)
    return value


def _kept_eligible(field: str, value: str) -> bool:
    if field == "age":
        return value.isdigit()
    if field == "sex":
        return value.replace("-", "").isalpha()
    return bool(value)


def _is_subject(persona: Any, subject: int | None) -> bool:
    """Whose placeholder becomes an edit; ``subject=None`` means everybody's."""
    return subject is None or int(persona) == subject


def _merge_address_parts(spans: list[dict], template: str, subject: int | None) -> list[dict]:
    """Join a subject's adjacent building number and street into one street span."""
    merged: list[dict] = []
    for span in spans:
        previous = merged[-1] if merged else None
        if (
            previous is not None
            and span["persona"] == previous["persona"]
            and _is_subject(span["persona"], subject)
            and {span["type"], previous["type"]} == ADDRESS_PARTS
            and ADDRESS_PART_GAP.match(template[previous["end"]:span["start"]])
        ):
            merged[-1] = {**previous, "end": span["end"], "type": "ADDRESS_STREET",
                          "value": template[previous["start"]:span["end"]]}
            continue
        merged.append(dict(span))
    return merged


def annotates_other_personas(row: Mapping[str, Any], *, subject: int = SUBJECT_PERSONA) -> bool:
    """Does the upstream annotation attribute any PII to someone but the subject?"""
    return any(
        int(item["persona"]) != subject
        for item in (*row["spans"], *row["kept_pii"])
    )


def mapped_field(span: Mapping[str, Any], template: str) -> str | None:
    if span["type"] == "DATE":
        # Same line only: a form's `Date of Birth:` label must not claim the
        # date on the line below it.
        context = template[max(0, span["start"] - BIRTH_CUE_WINDOW):span["start"]]
        context = context.rsplit("\n", 1)[-1]
        return "date_of_birth" if BIRTH_CUE.search(context) else None
    return SPAN_FIELDS.get(span["type"])


def plan_template(template: str, spans: Sequence[Mapping[str, Any]],
                  kept_pii: Sequence[Mapping[str, Any]], *,
                  subject: int | None = SUBJECT_PERSONA) -> tuple[str, list[Slot], Counter]:
    """Fill every placeholder that is not the subject's with its template value.

    Returns the filled text, the subject slots left to render from a profile
    (placeholders of a mapped type plus eligible kept AGE/SEX/IP values), and
    counts of what was filled: third-party PII of a mapped type
    (``third_party_mapped``) and unmapped placeholder types (``unmapped_<TYPE>``).

    ``subject=None`` reads the document as one person's: every mapped
    placeholder becomes a slot, whichever persona the annotation named.
    """
    counts: Counter = Counter()
    items: list[tuple[int, int, str, str, str]] = []
    ordered = sorted((dict(span) for span in spans), key=lambda s: (s["start"], s["end"]))
    for span in _merge_address_parts(ordered, template, subject):
        field = mapped_field(span, template)
        if field is not None and _is_subject(span["persona"], subject):
            items.append((span["start"], span["end"], "slot", field,
                          template[span["start"]:span["end"]]))
        else:
            items.append((span["start"], span["end"], "fill", span["value"], ""))
            if field is None:
                counts[f"unmapped_{span['type']}"] += 1
            else:
                counts["third_party_mapped"] += 1
    for kept in kept_pii:
        field = KEPT_FIELDS.get(kept["label"])
        if field and _is_subject(kept["persona"], subject) and _kept_eligible(field, kept["value"]):
            items.append((kept["start"], kept["end"], "slot", field, kept["value"]))
    items.sort(key=lambda item: (item[0], item[1]))

    parts: list[str] = []
    slots: list[Slot] = []
    cursor = delta = 0
    for start, end, kind, payload, original in items:
        if start < cursor or end > len(template):
            raise ValueError("Template annotations overlap or fall outside the text")
        parts.append(template[cursor:start])
        if kind == "fill":
            parts.append(payload)
            delta += len(payload) - (end - start)
        else:
            slots.append(Slot(start + delta, end + delta, payload, original))
            parts.append(template[start:end])
        cursor = end
    parts.append(template[cursor:])
    return "".join(parts), slots, counts


# --------------------------------------------------------------------------
# Profile pool access (workers)
# --------------------------------------------------------------------------


class ProfilePool:
    """Uniform draws from one split of the materialized pool, both subsets."""

    def __init__(self, paths: Mapping[str, Path], *, validation_size: int, split_seed: int):
        self._rows = {subset: ArrowRows(path) for subset, path in sorted(paths.items())}
        self._ordinals: dict[str, dict[str, Any]] = {split: {} for split in SPLITS}
        for subset, rows in self._rows.items():
            held_out = validation_flags(len(rows), validation_size, split_seed)
            self._ordinals["validation"][subset] = held_out.nonzero()[0]
            self._ordinals["train"][subset] = (~held_out).nonzero()[0]
        self._normalizers = {
            subset: ROW_NORMALIZERS[subset][1] if subset in ROW_NORMALIZERS else None
            for subset in self._rows
        }

    def row(self, subset: str, ordinal: int) -> tuple[str, dict[str, Any]]:
        row = self._rows[subset][int(ordinal)]
        normalize = self._normalizers[subset]
        if normalize is not None:
            row = normalize(row)
        return f"{subset}:{row[IDENTITY_COLUMN]}", row

    def sample(self, rng: random.Random, split: str, required: Sequence[str], *,
               exclude: str | None = None, attempts: int = 1000) -> tuple[str, dict[str, Any]]:
        """Draw a profile stating every required field, distinct from ``exclude``."""
        subsets = list(self._ordinals[split])
        sizes = [len(self._ordinals[split][subset]) for subset in subsets]
        total = sum(sizes)
        for _ in range(attempts):
            draw = rng.randrange(total)
            for subset, size in zip(subsets, sizes, strict=True):
                if draw < size:
                    break
                draw -= size
            identity, row = self.row(subset, self._ordinals[split][subset][draw])
            if identity == exclude:
                continue
            if all(row.get(field) not in (None, "") for field in required):
                return identity, row
        raise RuntimeError(f"No {split} profile with {sorted(required)} in {attempts} draws")


def materialize_pool(source_root: Path, subsets: Sequence[str], destination: Path,
                     keys: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Copy each subset's parquet into one memory-mappable Arrow stream.

    Random row access is what the pairing needs and what parquet cannot give;
    an IPC file is shared read-only by every worker through the page cache.
    """
    columns = [IDENTITY_COLUMN, *keys]
    materialized = {}
    for subset in subsets:
        shards = subset_shards(source_root, subset)
        require_source_columns(shards, columns)
        table = pq.read_table([str(path) for path in shards], columns=columns)
        path = destination / f"{subset}.arrow"
        with pa.OSFile(str(path), "wb") as sink, pa.ipc.new_stream(sink, table.schema) as writer:
            writer.write_table(table)
        materialized[subset] = {
            "path": path,
            "record_count": table.num_rows,
            "shards": [source_identity(shard, include_hash=True) for shard in shards],
        }
    return materialized


# --------------------------------------------------------------------------
# Worker side
# --------------------------------------------------------------------------

_WORKER: dict[str, Any] = {}


def _init_worker(config: Mapping[str, Any]) -> None:
    from src.edit_regen.models.regen import RegenTokenizer

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    qwen = RegenTokenizer.from_pretrained(QWEN_REPOSITORY, revision=QWEN_REVISION, use_fast=True)
    encoder = AutoTokenizer.from_pretrained(
        MODERNBERT_REPOSITORY, revision=MODERNBERT_REVISION, use_fast=True, padding_side="right"
    )
    pool = ProfilePool(
        {subset: Path(path) for subset, path in config["pool_paths"].items()},
        validation_size=int(config["validation_size"]),
        split_seed=int(config["split_seed"]),
    )
    _WORKER.update(qwen=qwen, encoder=encoder, pool=pool, keys=tuple(config["keys"]),
                   seed=int(config["seed"]), validation_percent=int(config["validation_percent"]),
                   upsample_factor=int(config["upsample_factor"]),
                   max_document_tokens=int(config["max_document_tokens"]),
                   single_persona=bool(config["single_persona"]),
                   subject=None if config["ignore_personas"] else SUBJECT_PERSONA)


def document_split(document_id: str, validation_percent: int) -> str:
    digest = hashlib.sha256(document_id.encode("utf-8")).hexdigest()
    return "validation" if int(digest, 16) % 100 < validation_percent else "train"


def _encoder_ids(profile: Mapping[str, Any], encoder, keys) -> list[int]:
    text, _ = render_profile(profile, keys)
    ids = [int(value) for value in encoder(text, add_special_tokens=True)["input_ids"]]
    if ids[0] != encoder.cls_token_id or ids[-1] != encoder.sep_token_id:
        raise RuntimeError("ModernBERT native special-token framing changed")
    return ids


def _render_chunk(payload: tuple[int, list[dict[str, Any]]]):
    """Pair, render, tokenize one chunk; return records per split and counts."""
    chunk_index, rows = payload
    qwen, encoder, pool, keys = (_WORKER[k] for k in ("qwen", "encoder", "pool", "keys"))
    records: dict[str, list[dict]] = {split: [] for split in SPLITS}
    counts: Counter = Counter()
    maxima: dict[str, dict[str, int]] = {split: {} for split in SPLITS}

    def bump(split: str, key: str, value: int) -> None:
        if value > maxima[split].get(key, 0):
            maxima[split][key] = value

    for row in rows:
        if _WORKER["single_persona"] and annotates_other_personas(row):
            counts["skipped_other_persona_pii"] += 1
            continue
        document_id = f"{row['source']}:{row['row_idx']}:{row['source_id']}"
        split = document_split(document_id, _WORKER["validation_percent"])
        try:
            text, slots, plan_counts = plan_template(row["template"], row["spans"], row["kept_pii"],
                                                     subject=_WORKER["subject"])
        except ValueError:
            counts["skipped_overlapping_annotations"] += 1
            continue
        counts.update(plan_counts)
        if not slots and not plan_counts["third_party_mapped"]:
            counts["skipped_no_mapped_pii"] += 1
            continue
        required = sorted({field for slot in slots for field in required_fields(slot.pii_type)})
        rng = random.Random(f"{_WORKER['seed']}:{document_id}")
        try:
            source_identity_, source_profile = pool.sample(rng, split, required)
            target_identity, target_profile = pool.sample(rng, split, required, exclude=source_identity_)
        except RuntimeError:
            counts["skipped_no_profile_with_required_fields"] += 1
            continue
        replacements = [
            Replacement(slot.start, slot.end, slot.pii_type,
                        slot_value(source_profile, slot), slot_value(target_profile, slot))
            for slot in slots
        ]
        source_text, target_text, char_spans = render_replacements(text, replacements)
        try:
            pair = tokenize_pair(source_text, target_text, char_spans, qwen)
        except (ValueError, AssertionError):
            counts["skipped_token_alignment"] += 1
            continue
        edits = pair["edit_spans"]
        document_tokens = len(pair["input_ids"])
        if _WORKER["max_document_tokens"] and document_tokens > _WORKER["max_document_tokens"]:
            counts["skipped_document_too_long"] += 1
            continue
        required_factor = max((required_upsample_factor(edit) for edit in edits), default=0)
        if required_factor > _WORKER["upsample_factor"]:
            counts["skipped_replacement_too_long"] += 1
            continue
        records[split].append({
            "source_index": int(row["_source_index"]), "document_id": document_id,
            "input_profile_id": source_identity_, "label_profile_id": target_identity,
            "length": pair["length"], "input_ids": pair["input_ids"], "labels": pair["labels"],
            "target_input_ids": pair["target_input_ids"],
            "encoder_input_ids": _encoder_ids(target_profile, encoder, keys),
            "pii_positions": list(pair["pii_positions"].items()),
            "edit_spans": edits, "char_spans": pair["char_spans"],
            "source_text": source_text, "target_text": target_text,
        })
        prefix = f"{split}/"
        counts[prefix + "documents"] += 1
        counts[prefix + f"documents_{row['source']}"] += 1
        counts[prefix + "source_tokens"] += len(pair["input_ids"])
        counts[prefix + "target_tokens"] += len(pair["target_input_ids"])
        counts[prefix + "edit_spans"] += len(edits)
        counts[prefix + "third_party_mapped_spans"] += plan_counts["third_party_mapped"]
        if len(pair["input_ids"]) != len(pair["target_input_ids"]):
            counts[prefix + "unequal_document_token_lengths"] += 1
        if not edits:
            counts[prefix + "copy_only_documents"] += 1
        for edit in edits:
            counts[prefix + f"field_{edit['pii_type']}"] += 1
            if len(edit["target_ids"]) != edit["source_end"] - edit["source_start"]:
                counts[prefix + "unequal_edit_token_lengths"] += 1
        bump(split, "max_required_upsample_factor", required_factor)
        bump(split, "max_edit_spans", len(edits))
        bump(split, "max_source_tokens", len(pair["input_ids"]))
        bump(split, "max_target_tokens", len(pair["target_input_ids"]))
        bump(split, "max_document_tokens", document_tokens)
    return chunk_index, records, counts, maxima


# --------------------------------------------------------------------------
# Parent side
# --------------------------------------------------------------------------


def template_shards(templates_root: Path, source: str) -> list[Path]:
    shards = sorted((templates_root / source / "parquet").glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No parquet shards under {templates_root / source / 'parquet'}")
    return shards


def _iter_template_chunks(shards_by_source: Mapping[str, Sequence[Path]], *, language: str,
                          chunk_size: int, limit: int | None) -> Iterator[tuple[int, list[dict]]]:
    """Yield chunks of English, leak-free templates in stable source order.

    ``_source_index`` is the row's ordinal over every source's shards before
    filtering, so it identifies the upstream row whatever the filter.
    """
    chunk_index = source_index = 0
    pending: list[dict] = []
    for source, shards in shards_by_source.items():
        taken = 0
        for path in shards:
            for batch in pq.ParquetFile(path).iter_batches(batch_size=chunk_size, columns=list(TEMPLATE_COLUMNS)):
                mask = pc.and_(pc.equal(batch["language"], language), pc.invert(batch["possible_leak"]))
                offsets = np.flatnonzero(mask.to_numpy(zero_copy_only=False))
                for row, offset in zip(batch.filter(mask).to_pylist(), offsets, strict=True):
                    if limit is not None and taken >= limit:
                        break
                    row["source"] = source
                    row["_source_index"] = source_index + int(offset)
                    pending.append(row)
                    taken += 1
                source_index += batch.num_rows
                while len(pending) >= chunk_size:
                    yield chunk_index, pending[:chunk_size]
                    pending = pending[chunk_size:]
                    chunk_index += 1
                if limit is not None and taken >= limit:
                    break
            if limit is not None and taken >= limit:
                break
    if pending:
        yield chunk_index, pending


def _profile_cache_manifests(profile_cache: Path | None, subsets: Sequence[str], *,
                             validation_size: int, split_seed: int,
                             record_counts: Mapping[str, int]) -> dict[str, Any]:
    """Record, and check against, the paired 10M cache the profiles are split like."""
    recorded: dict[str, Any] = {}
    if profile_cache is None:
        return recorded
    for subset in subsets:
        path = profile_cache / subset / CACHE_MANIFEST_FILENAME
        if not path.is_file():
            continue
        manifest = read_json(path, description=str(path))
        expected = {"validation_size": validation_size, "split_seed": split_seed}
        actual = {key: manifest.get(key) for key in expected}
        if actual != expected or manifest.get("source", {}).get("record_count") != record_counts[subset]:
            raise ValueError(
                f"{path} splits the pool with {actual} over "
                f"{manifest.get('source', {}).get('record_count')} rows; this build uses "
                f"{expected} over {record_counts[subset]}. The two would not share "
                "a validation split."
            )
        recorded[subset] = source_identity(path, include_hash=True)
    return recorded


def build_template_profile_cache(
    *,
    cache_path: str | Path,
    templates_root: str | Path = DEFAULT_TEMPLATES_ROOT,
    sources: Sequence[str] = DEFAULT_TEMPLATE_SOURCES,
    language: str = DEFAULT_LANGUAGE,
    profile_root: str | Path = DEFAULT_SOURCE_ROOT,
    subsets: Sequence[str] = DEFAULT_SUBSETS,
    profile_cache: str | Path | None = DEFAULT_PROFILE_CACHE,
    validation_size: int = DEFAULT_VALIDATION_SIZE,
    split_seed: int = DEFAULT_SPLIT_SEED,
    validation_percent: int = DEFAULT_VALIDATION_PERCENT,
    seed: int = DEFAULT_SEED,
    workers: int = 16,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    upsample_factor: int = DEFAULT_UPSAMPLE_FACTOR,
    max_document_tokens: int = DEFAULT_MAX_DOCUMENT_TOKENS,
    single_persona: bool = False,
    ignore_personas: bool = False,
    limit_per_source: int | None = None,
    force: bool = False,
    build_command: str = "bash bash_scripts/regen/precompute_template_profiles.bash",
) -> dict[str, Any]:
    """Build the template-profile cache and publish it atomically."""
    from src.edit_regen.models.regen import RegenTokenizer

    if not sources or not subsets:
        raise ValueError("at least one template source and one profile subset are required")
    if not 0 <= int(validation_percent) < 100:
        raise ValueError("validation_percent must be in [0, 100)")
    if int(chunk_size) <= 0:
        raise ValueError("chunk_size must be positive")
    if isinstance(upsample_factor, bool) or int(upsample_factor) < 1:
        raise ValueError("upsample_factor must be a positive integer")
    if int(max_document_tokens) < 0:
        raise ValueError("max_document_tokens must be non-negative (0 disables the cap)")
    templates_root = Path(templates_root).resolve()
    profile_root = Path(profile_root).resolve()
    destination = Path(cache_path).resolve()
    schema = TEN_M_PROFILE_SCHEMA
    workers = max(1, int(workers))

    qwen = RegenTokenizer.from_pretrained(QWEN_REPOSITORY, revision=QWEN_REVISION, use_fast=True)
    encoder = AutoTokenizer.from_pretrained(
        MODERNBERT_REPOSITORY, revision=MODERNBERT_REVISION, use_fast=True, padding_side="right"
    )
    shards_by_source = {source: template_shards(templates_root, source) for source in sources}
    arrow_schema = natural_arrow_schema()
    started = time.monotonic()

    with atomic_cache_directory(destination, force=force) as staging, \
            tempfile.TemporaryDirectory(prefix=".pool-", dir=destination.parent) as pool_dir:
        print("Materializing the profile pool for random access ...", flush=True)
        pool = materialize_pool(profile_root, subsets, Path(pool_dir), schema.keys)
        cache_manifests = _profile_cache_manifests(
            None if profile_cache is None else Path(profile_cache), subsets,
            validation_size=int(validation_size), split_seed=int(split_seed),
            record_counts={subset: entry["record_count"] for subset, entry in pool.items()},
        )
        worker_config = {
            "pool_paths": {subset: str(entry["path"]) for subset, entry in pool.items()},
            "keys": list(schema.keys), "validation_size": int(validation_size),
            "split_seed": int(split_seed), "seed": int(seed),
            "validation_percent": int(validation_percent),
            "upsample_factor": int(upsample_factor),
            "max_document_tokens": int(max_document_tokens),
            "single_persona": bool(single_persona),
            "ignore_personas": bool(ignore_personas),
        }
        counts: Counter = Counter()
        maxima: dict[str, dict[str, int]] = {split: {} for split in SPLITS}
        written = {split: 0 for split in SPLITS}
        sinks = {split: pa.OSFile(str(staging / f"{split}.arrow"), "wb") for split in SPLITS}
        writers = {split: pa.ipc.new_stream(sinks[split], arrow_schema) for split in SPLITS}
        bar = tqdm(desc="rendering templates", unit="doc", unit_scale=True, smoothing=0.05,
                   mininterval=2.0, dynamic_ncols=True, file=sys.stderr)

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
                           + sum(value for key, value in chunk_counts.items() if key.startswith("skipped_")))

        chunks = _iter_template_chunks(shards_by_source, language=language,
                                       chunk_size=int(chunk_size), limit=limit_per_source)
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

        for split in SPLITS:
            if len(ArrowRows(staging / f"{split}.arrow")) != written[split]:
                raise RuntimeError(f"{split}: Arrow row count changed after reopening")

        statistics = {
            split: {
                **{key[len(split) + 1:]: int(value) for key, value in sorted(counts.items())
                   if key.startswith(f"{split}/")},
                **maxima[split],
            }
            for split in SPLITS
        }
        manifest = {
            "complete": True,
            "schema_version": NATURAL_SCHEMA_VERSION,
            "algorithm": TEMPLATE_ALGORITHM,
            "build_command": build_command,
            "split_counts": dict(written),
            "seed": int(seed),
            "qwen_repository": QWEN_REPOSITORY,
            "qwen_revision": QWEN_REVISION,
            "qwen_tokenizer_fingerprint": tokenizer_fingerprint(qwen),
            "encoder_repository": MODERNBERT_REPOSITORY,
            "encoder_revision": MODERNBERT_REVISION,
            "encoder_tokenizer_fingerprint": tokenizer_fingerprint(encoder),
            "profile_schema": schema.name,
            "profile_keys": list(schema.keys),
            "profile_serialization": schema.serialization,
            "templates": {
                "root": str(templates_root),
                "language": language,
                "possible_leak": False,
                "subject_persona": None if ignore_personas else SUBJECT_PERSONA,
                "span_fields": SPAN_FIELDS,
                "kept_fields": KEPT_FIELDS,
                "composed_fields": {key: list(value) for key, value in COMPOSED_FIELDS.items()},
                "single_persona": bool(single_persona),
                "ignore_personas": bool(ignore_personas),
                "birth_cue": BIRTH_CUE.pattern,
                "birth_cue_window": BIRTH_CUE_WINDOW,
                "limit_per_source": limit_per_source,
                "shards": {source: [source_identity(path, include_hash=True) for path in shards]
                           for source, shards in shards_by_source.items()},
            },
            "profiles": {
                "root": str(profile_root),
                "validation_size": int(validation_size),
                "split_seed": int(split_seed),
                "subsets": {subset: {"record_count": entry["record_count"], "shards": entry["shards"],
                                     "row_normalizer": ROW_NORMALIZERS[subset][0] if subset in ROW_NORMALIZERS else None}
                            for subset, entry in pool.items()},
                "cache_manifests": cache_manifests,
            },
            "profile_sampling": (
                "independent uniform draws over both subsets of the pool split matching the "
                "document's split, conditioned only on the required fields being stated; "
                "distinct identities; no length filtering"
            ),
            "upsampling": {
                "factor": int(upsample_factor),
                "max_document_tokens": int(max_document_tokens) or None,
                "policy": (
                    "documents whose replacement in any field needs more than factor "
                    "CTC frames per source token are dropped (skipped.replacement_too_long); "
                    "documents longer than max_document_tokens are dropped "
                    "(skipped.document_too_long)"
                ),
            },
            "document_split": f"sha256(document_id) modulo 100 < {int(validation_percent)} validation",
            "document_id": "<source>:<row_idx>:<source_id>",
            "source_index": "row ordinal over the concatenated source shards before filtering",
            "third_party_policy": (
                "every mapped placeholder is an edit whatever persona it was "
                "annotated to, so the personas share one source and one target profile"
                if ignore_personas else
                "templates annotating any persona but the subject are dropped "
                "(skipped.other_persona_pii)"
                if single_persona else
                "placeholders of personas other than the subject, and of unmapped types, "
                "take their template value in both documents"
            ),
            "skipped": {key[len("skipped_"):]: int(value) for key, value in sorted(counts.items())
                        if key.startswith("skipped_")},
            "filled": {key: int(value) for key, value in sorted(counts.items())
                       if key.startswith(("unmapped_", "third_party_mapped"))},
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
    elapsed = time.monotonic() - started
    print(
        f"{total:,} rows ({written['train']:,} train / {written['validation']:,} validation), "
        f"{sum(manifest['skipped'].values()):,} templates skipped, in {elapsed / 60:.1f} min "
        f"-> {destination}",
        flush=True,
    )
    return manifest


class CachedTemplateProfileDataset(CachedNaturalProfileDataset):
    """The natural reader over a template-built cache."""

    algorithm = TEMPLATE_ALGORITHM

    def __init__(self, *args, precompute_command: str = "bash bash_scripts/regen/precompute_template_profiles.bash", **kwargs):
        self.precompute_command = precompute_command
        super().__init__(*args, **kwargs)

    def _fail(self, message):
        raise RuntimeError(
            f"Template profile cache at {self.cache_path}: {message}. Build it with:\n  {self.precompute_command}"
        )


__all__ = [
    "BIRTH_CUE",
    "COMPOSED_FIELDS",
    "DEFAULT_TEMPLATES_ROOT",
    "DEFAULT_TEMPLATE_SOURCES",
    "KEPT_FIELDS",
    "SPAN_FIELDS",
    "SUBJECT_PERSONA",
    "TEMPLATE_ALGORITHM",
    "CachedTemplateProfileDataset",
    "ProfilePool",
    "Slot",
    "annotates_other_personas",
    "build_template_profile_cache",
    "document_split",
    "materialize_pool",
    "plan_template",
    "required_fields",
    "slot_value",
]
