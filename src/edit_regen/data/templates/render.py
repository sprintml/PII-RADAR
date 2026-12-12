"""The worker side of a build: one chunk of templates in, rows and tallies out.

A worker plans each template once, renders it as many times as asked -- each
render drawing its own profiles and its own style -- tokenizes both documents,
and returns the rows of each split with the counts and maxima the manifest
reports (:mod:`~.manifest`).

Two documents are rejected rather than kept: one whose replacement, in any
field, needs more than ``upsample_factor`` CTC frames per source token (the
model decodes a replacement from the frames its own span expands into), and one
that would not fit Qwen3's 40,960 positions.
"""

from __future__ import annotations

import os
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.edit_regen.config.arguments import QWEN_REPOSITORY, QWEN_REVISION

from ..contracts import MIXTURES
from ..natural import render_replacements, required_upsample_factor, tokenize_pair
from ..profiles.pool import ProfilePool
from ..profiles.serialization import qwen_profiles_ids
from ..profiles.source import SPLITS
from .corpus import document_split, render_ids, template_id
from .insertion import insert_ip_slot
from .planning import Slot, UnownedSlot, plan_template, span_fields
from .values import prepare_document

_WORKER: dict[str, Any] = {}


def init_worker(config: Mapping[str, Any]) -> None:
    """Load the tokenizer and open the materialized pool once per worker process."""
    from src.edit_regen.models.regen import RegenTokenizer

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    _WORKER.update(
        qwen=RegenTokenizer.from_pretrained(QWEN_REPOSITORY, revision=QWEN_REVISION,
                                            use_fast=True),
        pool=ProfilePool(
            {subset: Path(path) for subset, path in config["pool_paths"].items()},
            validation_size=int(config["validation_size"]),
            split_seed=int(config["split_seed"]),
        ),
        keys=tuple(config["keys"]),
        seed=int(config["seed"]),
        validation_percent=int(config["validation_percent"]),
        upsample_factor=int(config["upsample_factor"]),
        renders_per_document=int(config["renders_per_document"]),
        max_document_tokens=int(config["max_document_tokens"]),
        insert_ip=bool(config["insert_ip"]),
        prefix_profiles=int(config["prefix_profiles"]),
        fields=span_fields(MIXTURES[config["mixture"]].taxonomy),
    )


def render_chunk(payload: tuple[int, list[dict[str, Any]]]):
    """Pair, render, tokenize one chunk; return records per split and counts."""
    chunk_index, rows = payload
    records: dict[str, list[dict]] = {split: [] for split in SPLITS}
    counts: Counter = Counter()
    maxima: dict[str, dict[str, int]] = {split: {} for split in SPLITS}
    for row in rows:
        _render_template(row, records, counts, maxima)
    # Per-subset address draws and parse failures, accumulated over every draw
    # this chunk made (`ProfilePool.sample`).
    pool = _WORKER["pool"]
    counts.update(pool.counts)
    pool.counts.clear()
    return chunk_index, records, counts, maxima


def _plan(row: Mapping[str, Any], counts: Counter) -> tuple[str, list[Slot]] | None:
    """The template's filled text and slots, or ``None`` when it is skipped (and counted)."""
    # A multiperson row says which person fills each placeholder; any other
    # row is one person's (`corpus.with_persons`).
    persons = int(row.get("persons", 1))
    try:
        text, slots, plan_counts = plan_template(
            row["template"], row["spans"], row["kept_pii"],
            language=row["language"], corpus=row["source"],
            fields=_WORKER["fields"], personas=persons > 1,
        )
    except UnownedSlot:
        counts["skipped_unowned_slot"] += 1
        return None
    except ValueError:
        counts["skipped_overlapping_annotations"] += 1
        return None
    counts.update(plan_counts)
    if not slots:
        counts["skipped_no_mapped_pii"] += 1
        return None
    return text, slots


def _render_template(row: Mapping[str, Any], records: dict[str, list[dict]], counts: Counter,
                     maxima: dict[str, dict[str, int]]) -> None:
    """Every render of one template, appended to its split's records."""
    identifier = template_id(row)
    split = document_split(identifier, _WORKER["validation_percent"])
    plan = _plan(row, counts)
    if plan is None:
        return
    text, slots = plan
    # The plan is the template's, so it is read once however many renders
    # draw profiles against it. An inserted IP is drawn per render, and its
    # renders are ids of their own so they draw other profiles than the
    # same template's rows in a cache without the insertion.
    insert_ip = _WORKER["insert_ip"]
    rendered_id = f"{identifier}+ip" if insert_ip else identifier
    for document_id in render_ids(rendered_id, _WORKER["renders_per_document"]):
        rendered = _render_document(row, document_id, text, slots, split=split, counts=counts)
        if rendered is not None:
            record, prepared_counts = rendered
            records[split].append(record)
            _tally(record, prepared_counts, row=row, split=split, counts=counts,
                   maxima=maxima[split])


def _render_document(row: Mapping[str, Any], document_id: str, text: str,
                     slots: Sequence[Slot], *, split: str,
                     counts: Counter) -> tuple[dict[str, Any], Counter] | None:
    """One render: its cache row and its profiles' own tallies, or ``None`` if skipped.

    Every reason a render is skipped is counted under ``skipped_<reason>``.
    """
    qwen = _WORKER["qwen"]
    document_text, document_slots = text, slots
    if _WORKER["insert_ip"]:
        try:
            document_text, document_slots = insert_ip_slot(
                text, slots, rng=random.Random(f"{_WORKER['seed']}:{document_id}:ip"),
            )
        except ValueError:
            counts["skipped_no_ip_position"] += 1
            return None
    prepared, prepare_counts = prepare_document(
        document_text, document_slots, pool=_WORKER["pool"],
        rng=random.Random(f"{_WORKER['seed']}:{document_id}"),
        style_rng=random.Random(f"{_WORKER['seed']}:{document_id}:style"),
        split=split, language=row["language"],
        prefix_profiles=_WORKER["prefix_profiles"],
    )
    counts.update(prepare_counts)
    if prepared is None:
        return None
    source_text, target_text, char_spans = render_replacements(
        prepared.text, prepared.replacements
    )
    try:
        pair = tokenize_pair(source_text, target_text, char_spans, qwen)
    except (ValueError, AssertionError):
        counts["skipped_token_alignment"] += 1
        return None
    edits = pair["edit_spans"]
    try:
        profile_ids = qwen_profiles_ids(prepared.target_profiles, qwen, _WORKER["keys"])
    except ValueError:
        counts["skipped_profile_holds_separator"] += 1
        return None
    document_tokens = len(profile_ids) + len(pair["input_ids"])
    if _WORKER["max_document_tokens"] and document_tokens > _WORKER["max_document_tokens"]:
        counts["skipped_document_too_long"] += 1
        return None
    if _required_factor(edits) > _WORKER["upsample_factor"]:
        counts["skipped_replacement_too_long"] += 1
        return None
    return {
        "source_index": int(row["_source_index"]), "document_id": document_id,
        # Several profiles are joined in prefix order.
        "input_profile_id": "|".join(prepared.source_identities),
        "label_profile_id": "|".join(prepared.target_identities),
        # -100 is the ignore index: the profile is context, never a gate
        # target. Spans and positions keep their document coordinates.
        "input_ids": [*profile_ids, *pair["input_ids"]],
        "labels": [-100] * len(profile_ids) + pair["labels"],
        "length": len(profile_ids) + pair["length"],
        "profile_length": len(profile_ids),
        "target_input_ids": pair["target_input_ids"],
        "pii_positions": list(pair["pii_positions"].items()),
        "edit_spans": edits, "char_spans": pair["char_spans"],
        "source_text": source_text, "target_text": target_text,
    }, prepared.counts


def _required_factor(edits: Sequence[Mapping[str, Any]]) -> int:
    """The widest CTC frames-per-token factor any edit of a document needs."""
    return max((required_upsample_factor(edit) for edit in edits), default=0)


def _tally(record: Mapping[str, Any], prepared_counts: Counter, *, row: Mapping[str, Any],
           split: str, counts: Counter, maxima: dict[str, int]) -> None:
    """Count one written row under its split, and raise the split's maxima."""
    profile_tokens = record["profile_length"]
    source_tokens = len(record["input_ids"]) - profile_tokens
    target_tokens = len(record["target_input_ids"])
    edits = record["edit_spans"]
    prefix = f"{split}/"
    for key, value in prepared_counts.items():
        counts[prefix + key] += value
    counts[prefix + "documents"] += 1
    counts[prefix + "ip_inserted"] += _WORKER["insert_ip"]
    counts[prefix + "profile_tokens"] += profile_tokens
    counts[prefix + f"documents_{row['source']}"] += 1
    counts[prefix + f"documents_language_{row['language']}"] += 1
    counts[prefix + "source_tokens"] += source_tokens
    counts[prefix + "target_tokens"] += target_tokens
    counts[prefix + "edit_spans"] += len(edits)
    if source_tokens != target_tokens:
        counts[prefix + "unequal_document_token_lengths"] += 1
    if not edits:
        counts[prefix + "copy_only_documents"] += 1
    for edit in edits:
        counts[prefix + f"field_{edit['pii_type']}"] += 1
        if len(edit["target_ids"]) != edit["source_end"] - edit["source_start"]:
            counts[prefix + "unequal_edit_token_lengths"] += 1
    for key, value in (("max_profile_tokens", profile_tokens),
                       ("max_required_upsample_factor", _required_factor(edits)),
                       ("max_edit_spans", len(edits)),
                       ("max_source_tokens", source_tokens),
                       ("max_target_tokens", target_tokens),
                       ("max_document_tokens", len(record["input_ids"]))):
        if value > maxima.get(key, 0):
            maxima[key] = value


__all__ = ["init_worker", "render_chunk"]
