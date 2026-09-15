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

The profiles are the pool's, rewritten as they are drawn
(:mod:`src.edit_regen.data.profiles.synthesis`): an ``ours`` street is redrawn
from its region's lexicon instead of repeating the city, and a generated
anglophone subset is drawn alongside the two real ones, because the pool is
1.35% anglophone and the English benchmarks are ~100% UK/US. Neither rewrite
touches the 10M parquet or the paired pool cache.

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
from string import Formatter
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
from .contracts import (
    COMPOSED_FIELDS,
    PII_TAXONOMY_FIELDS,
    TEN_M_PROFILE_SCHEMA,
)
from .natural import (
    NATURAL_SCHEMA_VERSION,
    CachedNaturalProfileDataset,
    Replacement,
    natural_arrow_schema,
    normalize_pii_positions,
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
    bounded_imap,
    require_source_columns,
    subset_shards,
    validation_flags,
)
from .profiles.serialization import render_profile
from .profiles.synthesis import (
    ANGLOPHONE_SUBSET,
    DEFAULT_ANGLOPHONE_SEED,
    AnglophoneProfiles,
    anglophone_manifest,
    render_row_normalizer,
)

TEMPLATE_ALGORITHM = "template-profile-independent-spans-v4"
# Both generations load. v4 changed only what the rendered documents say -- the
# profiles they draw and how their addresses are laid out -- so a v3 cache
# still satisfies the row layout and the upsampling contract this reader
# checks, and the two can be trained on side by side.
TEMPLATE_ALGORITHMS = ("template-profile-independent-spans-v3", TEMPLATE_ALGORITHM)
# The text-conditioned generation renders the same documents, but every row is
# ``[target profile in Qwen tokens, EOS, document, EOS]`` with labels -100 over
# the profile. Its row layout differs, so only its own reader loads it.
TEXT_PROFILE_TEMPLATE_ALGORITHM = "template-profile-text-prefix-v1"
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
# Generated anglophone profiles drawn alongside the pool's 10.67M rows, which
# are 1.35% anglophone against English benchmarks that are ~100% UK/US. At this
# size a quarter of the draws are en_GB/en_US/en_CA/en_AU/en_IE. 0 draws none.
DEFAULT_ANGLOPHONE_PROFILES = 3_500_000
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

# The taxonomy types the corpora annotate as verbatim `kept_pii` rather than as
# a placeholder, and which the build still rewrites from the profile.
KEPT_TYPES = ("AGE", "SEX", "IP_ADDRESS")
# The placeholder types rendered from a profile, and the profile field each
# takes its value from: the shared taxonomy minus what the build keeps verbatim
# (KEPT_TYPES above) and minus the two types it never rewrites outright
# (a standalone ADDRESS_BUILDINGNUM, a DATE without a birth cue).
SPAN_FIELDS: dict[str, str] = {
    pii_type: field
    for pii_type, field in PII_TAXONOMY_FIELDS.items()
    if pii_type not in KEPT_TYPES
}
# Verbatim (`kept_pii`) labels the 10M schema does have a field for, keyed by
# the label each corpus writes rather than by the taxonomy type: Privasis says
# `SEX` and `IP_ADDRESS`, OpenPII says `GENDER` for the same value spelled as a
# word (`Female`, `Two-spirit`) next to a `SEX` of `M`/`F`, and `IPV4` for an
# IP address. A label left out of this map is copy supervision, so the subject's
# own gender word or IP would never become an edit.
KEPT_FIELDS: dict[str, str] = {
    "AGE": PII_TAXONOMY_FIELDS["AGE"],
    "SEX": PII_TAXONOMY_FIELDS["SEX"],
    "GENDER": PII_TAXONOMY_FIELDS["SEX"],
    "IP_ADDRESS": PII_TAXONOMY_FIELDS["IP_ADDRESS"],
    "IPV4": PII_TAXONOMY_FIELDS["IP_ADDRESS"],
}
# OpenPII labels birth dates DATE like any other date; a DATE is a birth date
# only when the text right before it says so.
BIRTH_CUE = re.compile(r"(?i)\b(?:birth|born|dob|d\.o\.b\.?|birthday|birthdate)")
BIRTH_CUE_WINDOW = 40
# What may sit between a building number and a street for the two to be one
# address: whitespace, a comma, `#`, `No.`.
ADDRESS_PART_GAP = re.compile(r"^[\s,  ]*(?:#|No\.?)?[\s  ]*$", re.I)
ADDRESS_PARTS = frozenset({"ADDRESS_BUILDINGNUM", "ADDRESS_STREET"})
# How a `full_address` placeholder is laid out, and how often. The first cache
# rendered every one of its 1.2M ADDRESS edits as `street, postcode, city,
# country` (the last shape here), so the model only ever saw an address written
# one way and scored 0.025 on an AI4Privacy benchmark whose addresses are
# mostly a bare street. A shape is drawn per address instead (see
# `address_shapes`), weighted towards the bare street the benchmarks carry.
#
# A shape naming a field either profile leaves unstated is not drawn (the
# mockaroo half of the pool states `state` for 16% of its rows and `postcode`
# for 23%), so no address is rendered with an empty part. `{address}` names
# only a field every full_address slot already requires, so a shape can always
# be drawn.
ADDRESS_SHAPES: tuple[tuple[str, float], ...] = (
    ("{address}", 0.30),
    ("{address}, {city}", 0.15),
    ("{address}, {city}, {postcode}", 0.10),
    ("{address}, {postcode} {city}", 0.10),
    ("{address}, {city}, {state} {postcode}", 0.10),
    ("{address}\n{city}, {state} {postcode}\n{country}", 0.05),
    ("{address}, {postcode}, {city}, {country}", 0.20),
)
ADDRESS_SHAPE_FIELDS: dict[str, tuple[str, ...]] = {
    shape: tuple(field for _, field, _, _ in Formatter().parse(shape) if field)
    for shape, _ in ADDRESS_SHAPES
}
ADDRESS_SHAPE_INDEX: dict[str, int] = {
    shape: index for index, (shape, _) in enumerate(ADDRESS_SHAPES)
}
# Punctuation, case and whitespace are not what tells two annotated addresses
# apart, so they are flattened before one value is looked for inside another.
# Letters of any script survive: an English Privasis record quite often carries
# its address in the subject's own alphabet.
ADDRESS_VALUE_NOISE = re.compile(r"\W+")


@dataclass(frozen=True)
class Slot:
    """One subject span to fill from a profile, in filled-template coordinates.

    ``original`` is the value the upstream annotation found there -- the
    template itself holds a placeholder at ``start:end``. It is what the
    surface form of a rendered `sex` is matched to, and what tells two
    annotations of one address apart from two different addresses.
    """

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


def address_shape(rng: random.Random, *profiles: Mapping[str, Any]) -> str:
    """Draw one `ADDRESS_SHAPES` layout every given profile can fill.

    Every profile has to state the shape's fields, because the caller renders
    the source and the target address with the one shape it gets back.
    """
    eligible = [
        (shape, weight)
        for shape, weight in ADDRESS_SHAPES
        if all(
            profile.get(field) not in (None, "")
            for field in ADDRESS_SHAPE_FIELDS[shape]
            for profile in profiles
        )
    ]
    if not eligible:
        raise ValueError("No address shape fits the profiles; none states `address`")
    return rng.choices([shape for shape, _ in eligible],
                       weights=[weight for _, weight in eligible])[0]


def address_groups(slots: Sequence[Slot]) -> list[int | None]:
    """Group the ``full_address`` slots that annotate one address; ``None`` elsewhere.

    Two annotations are the same address when their values normalize equal, or
    when one contains the other: Privasis annotates a record's address in
    several surface variants (`12 High St` and `12 High St, Apt 4, Leeds LS1
    1AA` both marked ADDRESS, often back to back), and each would otherwise
    draw its own layout. Every ``full_address`` slot in a document renders the
    same profile's address anyway, so the grouping decides layout, never
    content. The group is the index of its first slot.
    """
    indices = [index for index, slot in enumerate(slots) if slot.pii_type == "full_address"]
    keys = {index: f" {ADDRESS_VALUE_NOISE.sub(' ', slots[index].original.casefold()).strip()} "
            for index in indices}
    parent = {index: index for index in indices}

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for position, index in enumerate(indices):
        for other in indices[position + 1:]:
            one, two = keys[index], keys[other]
            if one.strip() and two.strip() and (one in two or two in one):
                parent[find(other)] = find(index)
    return [find(index) if index in parent else None for index in range(len(slots))]


def address_shapes(rng: random.Random, slots: Sequence[Slot],
                   *profiles: Mapping[str, Any]) -> list[str | None]:
    """One shape per annotated address per document, ``None`` for every other slot.

    A shape is handed to both renderings of a slot: the source and the target
    address differ in their values, never in their layout. A source written as
    a bare street and a target as four comma-separated parts would not fit the
    frame-expanded source span the CTC target decodes from, and the document
    would be dropped (skipped.replacement_too_long) -- or, worse where it did
    fit, teach the editor to reshape an address it cannot see the shape of.

    It is drawn once per address rather than once per slot (`address_groups`),
    so a record that annotates one address four times over does not render it
    in four different layouts in a row.
    """
    shapes: list[str | None] = [None] * len(slots)
    drawn: dict[int, str] = {}
    for index, group in enumerate(address_groups(slots)):
        if group is None:
            continue
        if group not in drawn:
            drawn[group] = address_shape(rng, *profiles)
        shapes[index] = drawn[group]
    return shapes


def slot_value(profile: Mapping[str, Any], slot: Slot, shape: str | None = None) -> str:
    """Render the profile's value for a slot, matching the template's surface form."""
    if slot.pii_type == "name":
        return f"{profile['given_name']} {profile['last_name']}"
    if slot.pii_type == "full_address":
        if shape is None:
            raise ValueError("A full_address slot needs a shape from `address_shape`")
        return shape.format_map({
            field: str(profile[field]) for field in ADDRESS_SHAPE_FIELDS[shape]
        })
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
        gap = "" if previous is None else template[previous["end"]:span["start"]]
        if (
            previous is not None
            and span["persona"] == previous["persona"]
            and _is_subject(span["persona"], subject)
            and {span["type"], previous["type"]} == ADDRESS_PARTS
            and ADDRESS_PART_GAP.match(gap)
        ):
            merged[-1] = {**previous, "end": span["end"], "type": "ADDRESS_STREET",
                          "value": f"{previous['value']}{gap}{span['value']}"}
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
                          str(span.get("value") or "")))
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
    """Uniform draws from one split of the materialized pool and its generated rows.

    ``generated`` subsets (``AnglophoneProfiles``) are read like the
    materialized ones -- a row count and a row per ordinal -- and are split
    train/validation the same way, so a document never renders from a profile
    the other split also renders from. A draw is uniform over every row of
    every subset, so a generated subset's size is its share of the pool.
    """

    def __init__(self, paths: Mapping[str, Path], *, validation_size: int, split_seed: int,
                 generated: Mapping[str, Any] | None = None):
        self._rows: dict[str, Any] = {subset: ArrowRows(path)
                                      for subset, path in sorted(paths.items())}
        self._rows.update(sorted((generated or {}).items()))
        self._ordinals: dict[str, dict[str, Any]] = {split: {} for split in SPLITS}
        for subset, rows in self._rows.items():
            held_out = validation_flags(len(rows), validation_size, split_seed)
            self._ordinals["validation"][subset] = held_out.nonzero()[0]
            self._ordinals["train"][subset] = (~held_out).nonzero()[0]
        self._normalizers = {subset: render_row_normalizer(subset)[1] for subset in self._rows}

    def row(self, subset: str, ordinal: int) -> tuple[str, dict[str, Any]]:
        row = self._rows[subset][int(ordinal)]
        normalize = self._normalizers[subset]
        if normalize is not None:
            row = normalize(row)
        return f"{subset}:{row[IDENTITY_COLUMN]}", row

    def split_size(self, split: str) -> int:
        """How many profiles the split holds over every subset."""
        return sum(len(ordinals) for ordinals in self._ordinals[split].values())

    def nth(self, split: str, index: int) -> tuple[str, dict[str, Any]]:
        """The ``index``-th profile of the split, subsets in name order.

        Enumerating ``range(split_size(split))`` visits every profile of the
        split exactly once, which is what a caller drawing *without*
        replacement needs and :meth:`sample` cannot give.
        """
        remaining = int(index)
        if remaining < 0:
            raise IndexError(index)
        for subset, ordinals in self._ordinals[split].items():
            if remaining < len(ordinals):
                return self.row(subset, ordinals[remaining])
            remaining -= len(ordinals)
        raise IndexError(f"index {int(index)} outside the {self.split_size(split)} {split} profiles")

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
    encoder = None if config["text_profile"] else AutoTokenizer.from_pretrained(
        MODERNBERT_REPOSITORY, revision=MODERNBERT_REVISION, use_fast=True, padding_side="right"
    )
    anglophone = int(config["anglophone_profiles"])
    pool = ProfilePool(
        {subset: Path(path) for subset, path in config["pool_paths"].items()},
        validation_size=int(config["validation_size"]),
        split_seed=int(config["split_seed"]),
        generated={ANGLOPHONE_SUBSET: AnglophoneProfiles(
            anglophone, seed=int(config["anglophone_seed"]))} if anglophone else None,
    )
    _WORKER.update(qwen=qwen, encoder=encoder, pool=pool, keys=tuple(config["keys"]),
                   seed=int(config["seed"]), validation_percent=int(config["validation_percent"]),
                   upsample_factor=int(config["upsample_factor"]),
                   max_document_tokens=int(config["max_document_tokens"]),
                   single_persona=bool(config["single_persona"]),
                   text_profile=bool(config["text_profile"]),
                   subject=None if config["ignore_personas"] else SUBJECT_PERSONA)


def document_split(document_id: str, validation_percent: int) -> str:
    digest = hashlib.sha256(document_id.encode("utf-8")).hexdigest()
    return "validation" if int(digest, 16) % 100 < validation_percent else "train"


def text_profile_arrow_schema() -> pa.Schema:
    """The natural row layout with the profile inside the sequence.

    ``labels`` is signed so ``-100`` can mark the profile, ``encoder_input_ids``
    is gone (the profile is in ``input_ids``) and ``profile_length`` records
    where the document starts. ``edit_spans`` and ``pii_positions`` stay in
    document coordinates: the model resolves them against the columns after
    the profile's EOS, and the gate evaluators measure their padding offset
    from the label masks, which exclude the profile.
    """
    fields = []
    for field in natural_arrow_schema():
        if field.name == "labels":
            fields.append(pa.field("labels", pa.list_(pa.int32())))
        elif field.name == "encoder_input_ids":
            fields.append(pa.field("profile_length", pa.uint32()))
        else:
            fields.append(field)
    return pa.schema(fields)


def qwen_profile_ids(profile: Mapping[str, Any], qwen, keys, *, grammar=None) -> list[int]:
    """Qwen ids of ``profile`` rendered over ``keys`` in that order, closed by EOS.

    Built exactly as the 10M pool cache builds its ``input_ids``, so a pool row
    can stand in for this prefix when a benchmark is conditioned at evaluation.
    """
    if qwen.eos_token_id is None:
        raise RuntimeError("The Qwen tokenizer must define an EOS token")
    text, _ = render_profile(profile, keys, grammar=grammar)
    ids = [int(value) for value in qwen(text, add_special_tokens=False)["input_ids"]]
    return [*ids, int(qwen.eos_token_id)]


def encoder_profile_ids(profile: Mapping[str, Any], encoder, keys, *, grammar=None) -> list[int]:
    """ModernBERT ids of ``profile`` rendered over ``keys`` in that order.

    ``grammar`` defaults to the grammar of the schema owning ``keys``; a caller
    rendering a subset or permutation of a schema's keys must name it, since
    the lookup is by exact key tuple.
    """
    text, _ = render_profile(profile, keys, grammar=grammar)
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
        # Drawn from its own stream so the address layouts cannot shift which
        # profiles a document is paired with.
        shapes = address_shapes(random.Random(f"{_WORKER['seed']}:{document_id}:address"),
                                slots, source_profile, target_profile)
        replacements = [
            Replacement(slot.start, slot.end, slot.pii_type,
                        slot_value(source_profile, slot, shape),
                        slot_value(target_profile, slot, shape))
            for slot, shape in zip(slots, shapes, strict=True)
        ]
        source_text, target_text, char_spans = render_replacements(text, replacements)
        try:
            pair = tokenize_pair(source_text, target_text, char_spans, qwen)
        except (ValueError, AssertionError):
            counts["skipped_token_alignment"] += 1
            continue
        edits = pair["edit_spans"]
        # The text-conditioned row carries the target profile before the
        # document, so the position cap counts both.
        profile_ids = qwen_profile_ids(target_profile, qwen, keys) if _WORKER["text_profile"] else []
        document_tokens = len(profile_ids) + len(pair["input_ids"])
        if _WORKER["max_document_tokens"] and document_tokens > _WORKER["max_document_tokens"]:
            counts["skipped_document_too_long"] += 1
            continue
        required_factor = max((required_upsample_factor(edit) for edit in edits), default=0)
        if required_factor > _WORKER["upsample_factor"]:
            counts["skipped_replacement_too_long"] += 1
            continue
        record = {
            "source_index": int(row["_source_index"]), "document_id": document_id,
            "input_profile_id": source_identity_, "label_profile_id": target_identity,
            "length": pair["length"], "input_ids": pair["input_ids"], "labels": pair["labels"],
            "target_input_ids": pair["target_input_ids"],
            "pii_positions": list(pair["pii_positions"].items()),
            "edit_spans": edits, "char_spans": pair["char_spans"],
            "source_text": source_text, "target_text": target_text,
        }
        if _WORKER["text_profile"]:
            # -100 is the ignore index: the profile is context, never a gate
            # target. Spans and positions keep their document coordinates.
            record.update(
                input_ids=[*profile_ids, *pair["input_ids"]],
                labels=[-100] * len(profile_ids) + pair["labels"],
                length=len(profile_ids) + pair["length"],
                profile_length=len(profile_ids),
            )
        else:
            record["encoder_input_ids"] = encoder_profile_ids(target_profile, encoder, keys)
        records[split].append(record)
        prefix = f"{split}/"
        counts[prefix + "documents"] += 1
        if profile_ids:
            counts[prefix + "profile_tokens"] += len(profile_ids)
            bump(split, "max_profile_tokens", len(profile_ids))
        counts[prefix + f"documents_{row['source']}"] += 1
        counts[prefix + "source_tokens"] += len(pair["input_ids"])
        counts[prefix + "target_tokens"] += len(pair["target_input_ids"])
        counts[prefix + "edit_spans"] += len(edits)
        counts[prefix + f"source_profiles_{source_identity_.split(':', 1)[0]}"] += 1
        counts[prefix + f"target_profiles_{target_identity.split(':', 1)[0]}"] += 1
        groups = address_groups(slots)
        counts[prefix + "address_slots"] += sum(group is not None for group in groups)
        counts[prefix + "address_values"] += len({group for group in groups if group is not None})
        counts[prefix + "third_party_mapped_spans"] += plan_counts["third_party_mapped"]
        if len(pair["input_ids"]) != len(pair["target_input_ids"]):
            counts[prefix + "unequal_document_token_lengths"] += 1
        if not edits:
            counts[prefix + "copy_only_documents"] += 1
        for shape in shapes:
            # The weights are nominal: a shape naming a field either profile
            # leaves unstated is never drawn, so only the build knows the mix.
            if shape is not None:
                counts[prefix + f"address_shape_{ADDRESS_SHAPE_INDEX[shape]}"] += 1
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


def profile_cache_manifests(profile_cache: Path | None, subsets: Sequence[str], *,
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
    anglophone_profiles: int = DEFAULT_ANGLOPHONE_PROFILES,
    anglophone_seed: int = DEFAULT_ANGLOPHONE_SEED,
    workers: int = 16,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    upsample_factor: int = DEFAULT_UPSAMPLE_FACTOR,
    max_document_tokens: int = DEFAULT_MAX_DOCUMENT_TOKENS,
    single_persona: bool = False,
    ignore_personas: bool = False,
    text_profile: bool = False,
    limit_per_source: int | None = None,
    force: bool = False,
    build_command: str = "bash bash_scripts/regen/precompute_template_profiles.bash",
) -> dict[str, Any]:
    """Build the template-profile cache and publish it atomically.

    ``text_profile`` writes the text-conditioned generation: the target profile
    in Qwen tokens, closed by EOS, before each document in ``input_ids``, with
    no ModernBERT column (see :func:`text_profile_arrow_schema`).
    """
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
    if int(anglophone_profiles) < 0:
        raise ValueError("anglophone_profiles must be non-negative (0 draws none)")
    templates_root = Path(templates_root).resolve()
    profile_root = Path(profile_root).resolve()
    destination = Path(cache_path).resolve()
    schema = TEN_M_PROFILE_SCHEMA
    workers = max(1, int(workers))

    qwen = RegenTokenizer.from_pretrained(QWEN_REPOSITORY, revision=QWEN_REVISION, use_fast=True)
    encoder = None if text_profile else AutoTokenizer.from_pretrained(
        MODERNBERT_REPOSITORY, revision=MODERNBERT_REVISION, use_fast=True, padding_side="right"
    )
    shards_by_source = {source: template_shards(templates_root, source) for source in sources}
    arrow_schema = text_profile_arrow_schema() if text_profile else natural_arrow_schema()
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
            "validation_percent": int(validation_percent),
            "upsample_factor": int(upsample_factor),
            "max_document_tokens": int(max_document_tokens),
            "single_persona": bool(single_persona),
            "ignore_personas": bool(ignore_personas),
            "text_profile": bool(text_profile),
            "anglophone_profiles": int(anglophone_profiles),
            "anglophone_seed": int(anglophone_seed),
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
            "algorithm": TEXT_PROFILE_TEMPLATE_ALGORITHM if text_profile else TEMPLATE_ALGORITHM,
            "build_command": build_command,
            "split_counts": dict(written),
            "seed": int(seed),
            "qwen_repository": QWEN_REPOSITORY,
            "qwen_revision": QWEN_REVISION,
            "qwen_tokenizer_fingerprint": tokenizer_fingerprint(qwen),
            **(
                {
                    "profile_tokenizer": "qwen",
                    "profile_separator_id": int(qwen.eos_token_id),
                    "input_layout": (
                        "profile EOS document EOS; labels -100 over the profile and its "
                        "EOS; edit_spans and pii_positions in document coordinates"
                    ),
                }
                if text_profile else {
                    "encoder_repository": MODERNBERT_REPOSITORY,
                    "encoder_revision": MODERNBERT_REVISION,
                    "encoder_tokenizer_fingerprint": tokenizer_fingerprint(encoder),
                }
            ),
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
                "address_shapes": [{"shape": shape, "weight": weight}
                                   for shape, weight in ADDRESS_SHAPES],
                "address_shape_policy": (
                    "one shape per annotated address per document (annotations whose "
                    "values normalize equal, or contain one another, share it), drawn "
                    "from the shapes both profiles state every field of"
                ),
                "composed_fields": {key: list(value) for key, value in COMPOSED_FIELDS.items()},
                "single_persona": bool(single_persona),
                "ignore_personas": bool(ignore_personas),
                "text_profile": bool(text_profile),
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
                "independent uniform draws over every subset of the pool split matching the "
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
    """The natural reader over a template-built cache, of either generation."""

    algorithm = TEMPLATE_ALGORITHM
    readable_algorithms = TEMPLATE_ALGORITHMS

    def __init__(self, *args, precompute_command: str = "bash bash_scripts/regen/precompute_template_profiles.bash", **kwargs):
        self.precompute_command = precompute_command
        super().__init__(*args, **kwargs)

    def _fail(self, message):
        raise RuntimeError(
            f"Template profile cache at {self.cache_path}: {message}. Build it with:\n  {self.precompute_command}"
        )


class CachedTextProfileTemplateDataset(CachedTemplateProfileDataset):
    """The reader over a text-conditioned template cache: the profile is in the row.

    Only the text-conditioned ReGen reads these rows correctly, and it reads no
    other cache: the model and this reader both declare ``profile_prefix`` and
    the data bundle refuses a mismatch.
    """

    algorithm = TEXT_PROFILE_TEMPLATE_ALGORITHM
    readable_algorithms = (TEXT_PROFILE_TEMPLATE_ALGORITHM,)
    arrow_schema = staticmethod(text_profile_arrow_schema)
    profile_prefix = True

    def __getitem__(self, index):
        row = self._rows[self._index.resolve(index)]
        return {**row, "user_id": row["input_profile_id"], "label_user_id": row["label_profile_id"],
                "pii_positions": normalize_pii_positions(row["pii_positions"])}


__all__ = [
    "ADDRESS_SHAPES",
    "ADDRESS_SHAPE_FIELDS",
    "BIRTH_CUE",
    "COMPOSED_FIELDS",
    "DEFAULT_TEMPLATES_ROOT",
    "DEFAULT_TEMPLATE_SOURCES",
    "KEPT_FIELDS",
    "KEPT_TYPES",
    "SPAN_FIELDS",
    "SUBJECT_PERSONA",
    "TEMPLATE_ALGORITHM",
    "TEMPLATE_ALGORITHMS",
    "TEXT_PROFILE_TEMPLATE_ALGORITHM",
    "CachedTemplateProfileDataset",
    "CachedTextProfileTemplateDataset",
    "ProfilePool",
    "Slot",
    "annotates_other_personas",
    "build_template_profile_cache",
    "document_split",
    "encoder_profile_ids",
    "materialize_pool",
    "qwen_profile_ids",
    "text_profile_arrow_schema",
    "profile_cache_manifests",
    "plan_template",
    "address_groups",
    "address_shape",
    "address_shapes",
    "required_fields",
    "slot_value",
]
