"""Building the cache: read templates, draw profiles, render, tokenize, publish.

The parent walks the corpora and hands chunks to workers; a worker plans each
template once, renders it as many times as asked -- each render drawing its own
profiles and its own style -- tokenizes both documents, and returns rows with
the counts the manifest reports. The manifest is the whole contract: what was
read, what was drawn, what was written and what was dropped, so a cache can be
accepted or refused without rebuilding it.

Two documents are rejected rather than kept: one whose replacement, in any
field, needs more than ``upsample_factor`` CTC frames per source token (the
model decodes a replacement from the frames its own span expands into), and one
that would not fit Qwen3's 40,960 positions.
"""

from __future__ import annotations

import json
import os
import random
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import pyarrow as pa
from tqdm.auto import tqdm

from src.edit_regen.config.arguments import QWEN_REPOSITORY, QWEN_REVISION

from ..cache_utils import (
    CACHE_MANIFEST_FILENAME,
    ArrowRows,
    atomic_cache_directory,
    source_identity,
    tokenizer_fingerprint,
    write_json,
)
from ..contracts import COMPOSED_FIELDS, DEFAULT_MIXTURE, DERIVED_FIELDS, MIXTURES
from ..natural import (
    NATURAL_SCHEMA_VERSION,
    render_replacements,
    required_upsample_factor,
    tokenize_pair,
)
from ..profiles.pool import (
    DEFAULT_SOURCE_ROOT,
    DEFAULT_SPLIT_SEED,
    DEFAULT_SUBSETS,
    DEFAULT_VALIDATION_SIZE,
    MAX_UNPARSEABLE_ADDRESS_SHARE,
    SPLITS,
    STREET_LINE_ORDERS,
    ProfilePool,
    bounded_imap,
    materialize_pool,
    profile_cache_manifests,
    require_profile_cache,
)
from ..profiles.serialization import PROFILE_PREFIX_SEPARATOR, qwen_profiles_ids
from ..profiles.synthesis import (
    ALPHANUMERIC_POSTCODE_LAYOUTS,
    ALPHANUMERIC_POSTCODE_SHARE,
    POSTCODE_LETTERS,
    render_row_normalizer,
)
from .addresses import (
    ADDRESS_SHAPES,
    COUNTRY_SHORTEN_SHARE,
    STATE_SHORTEN_SHARE,
)
from .corpus import (
    ALL_LANGUAGES,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_LANGUAGE,
    DEFAULT_RENDERS_PER_DOCUMENT,
    DEFAULT_SEED,
    DEFAULT_TEMPLATE_SOURCES,
    DEFAULT_TEMPLATES_ROOT,
    DEFAULT_VALIDATION_PERCENT,
    document_split,
    iter_template_chunks,
    render_ids,
    sample_source_indices,
    template_id,
    template_shards,
)
from .dataset import TEMPLATE_ALGORITHM, text_profile_arrow_schema
from .dates import NUMERIC_FORMATS, language_formats
from .insertion import MIN_WORDS_FROM_PII, insert_ip_slot
from .planning import (
    ADDRESS_SUBPART_WORDS,
    BIRTH_CUE_STEMS,
    BIRTH_CUE_SUBSTRING_LANGUAGES,
    BIRTH_CUE_TRAILING_WINDOW,
    BIRTH_CUE_UNIVERSAL_STEMS,
    BIRTH_CUE_WINDOW,
    KEPT_FIELDS,
    UnownedSlot,
    plan_template,
    span_fields,
)
from .subdivisions import SUBDIVISION_CODES, SUBDIVISION_TYPE_PREFIXES
from .values import prepare_document

# The model reads each document once, one position per source token, and
# decodes a replacement from the upsample_factor CTC frames each of its span's
# tokens expands into. A document whose replacement in any field needs a larger
# factor than this is rejected (skipped.replacement_too_long), so the cache
# loads at model.architecture.upsample_factor equal to it. At 10 a replacement
# may run ten times its span's source length, which is what keeps the long
# composed addresses and spelled-out dates this mixture writes.
DEFAULT_UPSAMPLE_FACTOR = 10
# Qwen3 has 40,960 positions; the profile prefix takes a few of them. A document
# longer than this is dropped (skipped.document_too_long) rather than aborting a
# run hours in. No real template comes close. 0 disables.
DEFAULT_MAX_DOCUMENT_TOKENS = 40_000
DEFAULT_CACHE_ROOT = "data/profile_conditioned_templates"
# The data mixture this package renders, as the directory name records it. It
# is not the algorithm version: the algorithm is what the reader refuses on
# (`dataset.TEMPLATE_ALGORITHM`), and a directory's suffix has never tracked it.
MIXTURE_GENERATION = DEFAULT_MIXTURE
# A build renders one mixture (`contracts.MIXTURES`): its profile schema is the
# prefix and the draws, its taxonomy the placeholder types it edits. A mixture
# other than the default names its caches in place of the generation:
# `benchmaxx` is the v2 templates and v2 training profiles
# (`/storage4/scronion/dataset_{templates,training}_v2`), whose usernames,
# URLs, occupations, employers, record and account numbers are edits.
#
# The template layout version a mixture's placeholder types exist in
# (`manifest.json`'s `template_version`; v1 shards record none).
MIXTURE_TEMPLATE_VERSIONS = {"benchmaxx": 2}
# Target profiles in every row's prefix. One is the recipe; more is the
# several-person layout: the profiles joined by newlines and closed by the one
# EOS, profile k being what person k is rewritten towards, a person past the
# last profile wrapping around, and positions no person reaches holding
# distractors (`values.prepare_document`).
DEFAULT_PREFIX_PROFILES = 1


def cache_directory_name(*, language: str = DEFAULT_LANGUAGE,
                         sources: Sequence[str] = DEFAULT_TEMPLATE_SOURCES,
                         seed: int = DEFAULT_SEED,
                         renders_per_document: int = DEFAULT_RENDERS_PER_DOCUMENT,
                         upsample_factor: int = DEFAULT_UPSAMPLE_FACTOR,
                         validation_percent: int = DEFAULT_VALIDATION_PERCENT,
                         limit_per_source: int | None = None,
                         insert_ip: bool = False,
                         sample_documents: int | None = None,
                         mixture: str = MIXTURE_GENERATION,
                         persons: bool = False,
                         prefix_profiles: int = DEFAULT_PREFIX_PROFILES,
                         root: str | Path = DEFAULT_CACHE_ROOT) -> str:
    """Where a build writes, named for how it differs from the defaults.

    The defaults are the mixture, so a cache built from them carries no option
    in its name at all; every deviation appends one token, in a fixed order, so
    two caches that differ cannot collide and a name says what it was built
    with. ``--output`` still overrides the whole thing.
    """
    stem = "_".join(sorted(sources)) if set(sources) != set(DEFAULT_TEMPLATE_SOURCES) \
        else "openpii_privasis"
    tag = "multilingual" if language == ALL_LANGUAGES else str(language)
    parts = [f"{stem}_{tag}_{mixture}"]
    if int(renders_per_document) != DEFAULT_RENDERS_PER_DOCUMENT:
        parts.append(f"x{int(renders_per_document)}")
    if int(upsample_factor) != DEFAULT_UPSAMPLE_FACTOR:
        parts.append(f"upsample{int(upsample_factor)}")
    if int(seed) != DEFAULT_SEED:
        parts.append(f"seed{int(seed)}")
    if int(validation_percent) != DEFAULT_VALIDATION_PERCENT:
        parts.append(f"val{int(validation_percent)}")
    if limit_per_source is not None:
        parts.append(f"limit{int(limit_per_source)}")
    if persons:
        parts.append("persons")
    if int(prefix_profiles) != DEFAULT_PREFIX_PROFILES:
        parts.append(f"profiles{int(prefix_profiles)}")
    if insert_ip:
        parts.append("ip")
    if sample_documents is not None:
        parts.append(f"n{int(sample_documents)}")
    return str(Path(root) / "_".join(parts))


# --------------------------------------------------------------------------
# Worker side
# --------------------------------------------------------------------------

_WORKER: dict[str, Any] = {}


def _init_worker(config: Mapping[str, Any]) -> None:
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
    qwen, pool, keys = (_WORKER[key] for key in ("qwen", "pool", "keys"))
    records: dict[str, list[dict]] = {split: [] for split in SPLITS}
    counts: Counter = Counter()
    maxima: dict[str, dict[str, int]] = {split: {} for split in SPLITS}

    def bump(split: str, key: str, value: int) -> None:
        if value > maxima[split].get(key, 0):
            maxima[split][key] = value

    for row in rows:
        identifier = template_id(row)
        split = document_split(identifier, _WORKER["validation_percent"])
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
            continue
        except ValueError:
            counts["skipped_overlapping_annotations"] += 1
            continue
        counts.update(plan_counts)
        if not slots:
            counts["skipped_no_mapped_pii"] += 1
            continue
        # The plan is the template's, so it is read once however many renders
        # draw profiles against it. An inserted IP is drawn per render, and its
        # renders are ids of their own so they draw other profiles than the
        # same template's rows in a cache without the insertion.
        insert_ip = _WORKER["insert_ip"]
        rendered_id = f"{identifier}+ip" if insert_ip else identifier
        for document_id in render_ids(rendered_id, _WORKER["renders_per_document"]):
            document_text, document_slots = text, slots
            if insert_ip:
                try:
                    document_text, document_slots = insert_ip_slot(
                        text, slots, rng=random.Random(f"{_WORKER['seed']}:{document_id}:ip"),
                    )
                except ValueError:
                    counts["skipped_no_ip_position"] += 1
                    continue
            prepared, prepare_counts = prepare_document(
                document_text, document_slots, pool=pool,
                rng=random.Random(f"{_WORKER['seed']}:{document_id}"),
                style_rng=random.Random(f"{_WORKER['seed']}:{document_id}:style"),
                split=split, language=row["language"],
                prefix_profiles=_WORKER["prefix_profiles"],
            )
            counts.update(prepare_counts)
            if prepared is None:
                continue
            source_text, target_text, char_spans = render_replacements(
                prepared.text, prepared.replacements
            )
            try:
                pair = tokenize_pair(source_text, target_text, char_spans, qwen)
            except (ValueError, AssertionError):
                counts["skipped_token_alignment"] += 1
                continue
            edits = pair["edit_spans"]
            try:
                profile_ids = qwen_profiles_ids(prepared.target_profiles, qwen, keys)
            except ValueError:
                counts["skipped_profile_holds_separator"] += 1
                continue
            document_tokens = len(profile_ids) + len(pair["input_ids"])
            if _WORKER["max_document_tokens"] and document_tokens > _WORKER["max_document_tokens"]:
                counts["skipped_document_too_long"] += 1
                continue
            required_factor = max((required_upsample_factor(edit) for edit in edits),
                                  default=0)
            if required_factor > _WORKER["upsample_factor"]:
                counts["skipped_replacement_too_long"] += 1
                continue
            records[split].append({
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
            })
            prefix = f"{split}/"
            for key, value in prepared.counts.items():
                counts[prefix + key] += value
            counts[prefix + "documents"] += 1
            counts[prefix + "ip_inserted"] += insert_ip
            counts[prefix + "profile_tokens"] += len(profile_ids)
            counts[prefix + f"documents_{row['source']}"] += 1
            counts[prefix + f"documents_language_{row['language']}"] += 1
            counts[prefix + "source_tokens"] += len(pair["input_ids"])
            counts[prefix + "target_tokens"] += len(pair["target_input_ids"])
            counts[prefix + "edit_spans"] += len(edits)
            if len(pair["input_ids"]) != len(pair["target_input_ids"]):
                counts[prefix + "unequal_document_token_lengths"] += 1
            if not edits:
                counts[prefix + "copy_only_documents"] += 1
            for edit in edits:
                counts[prefix + f"field_{edit['pii_type']}"] += 1
                if len(edit["target_ids"]) != edit["source_end"] - edit["source_start"]:
                    counts[prefix + "unequal_edit_token_lengths"] += 1
            bump(split, "max_profile_tokens", len(profile_ids))
            bump(split, "max_required_upsample_factor", required_factor)
            bump(split, "max_edit_spans", len(edits))
            bump(split, "max_source_tokens", len(pair["input_ids"]))
            bump(split, "max_target_tokens", len(pair["target_input_ids"]))
            bump(split, "max_document_tokens", document_tokens)
    # Per-subset address draws and parse failures, accumulated over every draw
    # this chunk made (`ProfilePool.sample`).
    counts.update(pool.counts)
    pool.counts.clear()
    return chunk_index, records, counts, maxima


# --------------------------------------------------------------------------
# Parent side
# --------------------------------------------------------------------------


def _manifest(*, counts: Counter, maxima: Mapping[str, Mapping[str, int]],
              written: Mapping[str, int], languages: Sequence[str], qwen,
              schema, templates_root: Path, profile_root: Path, language: str,
              shards_by_source: Mapping[str, Sequence[Path]], pool: Mapping[str, Any],
              cache_manifests: Mapping[str, Any], seed: int, validation_size: int,
              split_seed: int, validation_percent: int, renders_per_document: int,
              upsample_factor: int, max_document_tokens: int,
              limit_per_source: int | None, insert_ip: bool,
              sample: Mapping[str, int] | None, build_command: str,
              mixture: str, persons_root: Path | None,
              prefix_profiles: int) -> dict[str, Any]:
    statistics = {
        split: {
            **{key[len(split) + 1:]: int(value) for key, value in sorted(counts.items())
               if key.startswith(f"{split}/")},
            **maxima[split],
        }
        for split in SPLITS
    }
    # The draws are made per document, not per split, so they are reported once
    # for the build rather than under either split.
    address_parse = {
        subset: {
            "draws": int(counts[f"address_draws_{subset}"]),
            "unparseable": int(counts[f"unparseable_address_{subset}"]),
        }
        for subset in sorted(key[len("address_draws_"):] for key in counts
                             if key.startswith("address_draws_"))
    }
    return {
        "complete": True,
        "schema_version": NATURAL_SCHEMA_VERSION,
        "algorithm": TEMPLATE_ALGORITHM,
        "build_command": build_command,
        "mixture": mixture,
        "split_counts": dict(written),
        "seed": int(seed),
        "qwen_repository": QWEN_REPOSITORY,
        "qwen_revision": QWEN_REVISION,
        "qwen_tokenizer_fingerprint": tokenizer_fingerprint(qwen),
        "profile_tokenizer": "qwen",
        "profile_separator_id": int(qwen.eos_token_id),
        "prefix_profiles": int(prefix_profiles),
        "input_layout": (
            "the target profile in Qwen tokens, one EOS, then the document and "
            "its EOS; labels -100 over the profile and its EOS; edit_spans and "
            "pii_positions in document coordinates"
        ) if int(prefix_profiles) == 1 else (
            f"{int(prefix_profiles)} target profiles in Qwen tokens, joined by "
            f"{PROFILE_PREFIX_SEPARATOR!r} in person order, one EOS, then the "
            "document and its EOS; labels -100 over the prefix and its EOS; "
            "edit_spans and pii_positions in document coordinates; "
            "input_profile_id and label_profile_id join the source and the "
            "prefix identities with '|'"
        ),
        "profile_schema": schema.name,
        "profile_keys": list(schema.keys),
        "profile_serialization": schema.serialization,
        "templates": {
            "root": str(templates_root),
            "language": language,
            "possible_leak": False,
            "personas": (
                "every document is read as one person's: a mapped placeholder is "
                "an edit whichever persona the corpus attributed it to, so the "
                "people a template tells apart share the source profile in the "
                "input and the target profile in the target"
            ) if persons_root is None else (
                "order persons: a row the multiperson set holds takes its spans and "
                "kept values from there, where persona k is the k-th distinct value "
                "of a field (a person-name cluster for names), and every other row "
                "is one person's; person k renders source and target profile "
                f"(k - 1) mod {int(prefix_profiles)}; all identities of a document "
                "are distinct, and persons whose slots write the same kind of value "
                "draw profiles that differ in it on both sides "
                "(values.DISTINCT_KEYS); prefix positions no person reaches hold "
                "distractor profiles from the document's split; an inserted IP "
                "address is person 1's (statistics.documents_persons_<k>, "
                "wrapped_documents, distractor_profiles, persona_gaps; "
                "skipped.unowned_slot)"
            ),
            "persons_root": None if persons_root is None else str(persons_root),
            "persons_shards": None if persons_root is None else {
                source: [source_identity(persons_root / source / "parquet" / path.name,
                                         include_hash=True) for path in shards]
                for source, shards in shards_by_source.items()
            },
            "span_fields": span_fields(MIXTURES[mixture].taxonomy),
            "kept_fields": KEPT_FIELDS,
            "renders_per_document": int(renders_per_document),
            "composed_fields": {key: list(value) for key, value in COMPOSED_FIELDS.items()},
            "address_shapes": [{"shape": shape, "weight": weight}
                               for shape, weight in ADDRESS_SHAPES],
            "address_shape_policy": (
                "one shape per annotated address per document (annotations whose "
                "values normalize equal, or contain one another, share it), drawn "
                "from the shapes both profiles state every field of"
            ),
            "address_parts": {
                "derived_fields": {field: list(sources)
                                   for field, sources in DERIVED_FIELDS.items()},
                "street_line_orders": dict(sorted(STREET_LINE_ORDERS.items())),
                "policy": (
                    "the profile states its whole address and keeps it; a street, "
                    "a building number and every composed layout are cut out of it "
                    "at render time, after the `postcode, city, country` the row "
                    "restates from its own columns is removed "
                    "(profiles.pool.address_body); a street whose upstream original "
                    "already carried a digit renders the region-joined street line "
                    "instead, so the document keeps the shape its author gave it; a "
                    "secondary unit is dropped from both parts and shown only "
                    "through a composed address; a row whose address will not cut "
                    "is redrawn (statistics.unparseable_address_<subset> against "
                    "address_draws_<subset>)"
                ),
                "address_subpart_as_city": (
                    f"an ADDRESS annotation of at most {ADDRESS_SUBPART_WORDS} words "
                    "with no digit is a bare place name and is planned as a city "
                    "slot (statistics.address_subpart_as_city)"
                ),
            },
            "state_codes": {
                "share": STATE_SHORTEN_SHARE,
                "regions": {region: len(entries)
                            for region, entries in sorted(SUBDIVISION_CODES.items())},
                "type_prefixes": list(SUBDIVISION_TYPE_PREFIXES),
                "policy": (
                    f"{STATE_SHORTEN_SHARE:.0%} of documents write the state short "
                    "wherever a short form exists -- its official code, else its "
                    "name without a leading type word -- and the rest write it in "
                    "full; the draw is per document, so a source and its target are "
                    "always written the same way, and the profile always states the "
                    "long name; the draw is resolved against the pair, so a "
                    "document only shortens where both profiles have a short form "
                    "(statistics.state_shortened against state_slots)"
                ),
            },
            "country_codes": {
                "share": COUNTRY_SHORTEN_SHARE,
                "policy": (
                    f"{COUNTRY_SHORTEN_SHARE:.0%} of documents write the country as "
                    "the ISO 3166-1 alpha-2 code the row already states in "
                    "`region`, and the rest write the name; drawn per document "
                    "against the pair like the state, and only where the code "
                    "differs from what the row writes as `country` -- 16.8% of the "
                    "pool's rows already write the code there "
                    "(statistics.country_shortened against country_slots)"
                ),
            },
            "postcode_formats": {
                "share": ALPHANUMERIC_POSTCODE_SHARE,
                "layouts": [{"layout": layout, "weight": weight}
                            for layout, weight in ALPHANUMERIC_POSTCODE_LAYOUTS],
                "letters": POSTCODE_LETTERS,
                "policy": (
                    f"{ALPHANUMERIC_POSTCODE_SHARE:.0%} of profiles have their "
                    "all-numeric postcode rewritten into a letter-bearing national "
                    "layout, spending the row's own digits first; this is a rewrite "
                    "of the profile, not of the document, so the text profile and "
                    "the document state the same postcode and the edit stays a copy "
                    "(statistics.postcode_alphanumeric against postcode_slots)"
                ),
            },
            "date_formats": {
                "numeric": list(NUMERIC_FORMATS),
                "by_language": language_formats(sorted(languages)),
                "policy": (
                    "a birth date is written in one layout drawn per document out "
                    "of six numeric ones and the ten its language's family writes, "
                    "and the source and the target are written in the same one; the "
                    "profile keeps the pool's own rendering, so the edit is "
                    "'re-render this date the way this document writes dates'; a "
                    "date neither profile's rendering parses leaves both sides "
                    "verbatim (statistics.date_format_fallback against date_slots, "
                    "and statistics.date_format_<index> for the mix)"
                ),
            },
            "birth_cue": {
                "stems": {language: list(stems)
                          for language, stems in sorted(BIRTH_CUE_STEMS.items())},
                "universal_stems": list(BIRTH_CUE_UNIVERSAL_STEMS),
                "substring_languages": sorted(BIRTH_CUE_SUBSTRING_LANGUAGES),
                "window": BIRTH_CUE_WINDOW,
                "trailing_window": BIRTH_CUE_TRAILING_WINDOW,
                "policy": (
                    "a DATE placeholder becomes date_of_birth when a stem of the "
                    f"row's own language (plus DOB/D.O.B everywhere) occurs in the "
                    f"{BIRTH_CUE_WINDOW} code points before it on its line, the "
                    f"{BIRTH_CUE_TRAILING_WINDOW} after it on its line, or -- only "
                    "where nothing but whitespace or markup precedes it on its line "
                    "-- on the line above; a row whose language is not in the table "
                    "is read with every language's stems at once "
                    "(statistics.field_date_of_birth_<corpus>_<lang>, "
                    "unmapped_DATE_<corpus>_<lang>)"
                ),
            },
            "limit_per_source": limit_per_source,
            "sample_documents": None if sample is None else {
                **sample,
                "policy": (
                    "a uniform draw without replacement over every leak-free row of "
                    "the build's language across all its sources, seeded by the "
                    "build seed; the split is still each template's own, so the "
                    "validation rows are held-out templates; a drawn template the build then skips is not "
                    "replaced, so the split counts fall short of the draw by the "
                    "skipped counts"
                ),
            },
            "ip_insertion": None if not insert_ip else {
                "policy": (
                    "one ip_address slot per document, added before profiles are "
                    "drawn in front of a word drawn uniformly over the words at least "
                    f"{MIN_WORDS_FROM_PII} words clear of every other slot, with a "
                    "space after it and no label or bracket pointing at it; rendered "
                    "from both profiles, so it is an edit (statistics.ip_inserted); a "
                    "template with no such word is skipped (skipped.no_ip_position)"
                ),
            },
            "shards": {source: [source_identity(path, include_hash=True) for path in shards]
                       for source, shards in shards_by_source.items()},
        },
        "profiles": {
            "root": str(profile_root),
            "validation_size": int(validation_size),
            "split_seed": int(split_seed),
            "subsets": {subset: {"record_count": entry["record_count"],
                                 "shards": entry["shards"],
                                 "row_normalizer": render_row_normalizer(subset)[0]}
                        for subset, entry in pool.items()},
            "cache_manifests": dict(cache_manifests),
        },
        "profile_sampling": (
            "independent uniform draws over every subset of the pool split matching "
            "the document's split, conditioned only on the required fields being "
            "stated; distinct identities; no length filtering"
        ) + ("" if int(renders_per_document) == 1 else
             f"; drawn afresh for each of the {int(renders_per_document)} renders of "
             "a template, which share nothing but the document"),
        "upsampling": {
            "factor": int(upsample_factor),
            "max_document_tokens": int(max_document_tokens) or None,
            "policy": (
                "documents whose replacement in any field needs more than factor "
                "CTC frames per source token are dropped "
                "(skipped.replacement_too_long); documents longer than "
                "max_document_tokens are dropped (skipped.document_too_long)"
            ),
        },
        "document_split": (
            f"sha256(document_id) modulo 100 < {int(validation_percent)} validation"
        ),
        "document_id": (
            "<source>:<row_idx>:<source_id>, suffixed +ip when an IP slot was "
            "inserted, and <document_id>#<k> for the second and later renders of "
            "a template; the split is read from the bare upstream id"
        ),
        "source_index": "row ordinal over the concatenated source shards before filtering",
        "skipped": {key[len("skipped_"):]: int(value) for key, value in sorted(counts.items())
                    if key.startswith("skipped_")},
        "filled": {key: int(value) for key, value in sorted(counts.items())
                   if key.startswith("unmapped_")},
        # Decided once per template, before any profile is drawn, so these are
        # counts of upstream annotations rather than of rendered rows and do not
        # multiply with `renders_per_document`.
        "planning": {key: int(value) for key, value in sorted(counts.items())
                     if key.startswith(("address_subpart_as_city",
                                        "field_date_of_birth_"))},
        "statistics": statistics,
        "address_parse": address_parse,
        "upsample_factor": int(upsample_factor),
        "max_required_upsample_factor": max(
            (maxima[split].get("max_required_upsample_factor", 0) for split in SPLITS),
            default=0,
        ),
    }


def require_template_version(templates_root: Path, sources: Sequence[str],
                             mixture: str) -> None:
    """Refuse shards older than the placeholder types a mixture edits.

    A v1 shard keeps the benchmaxx types verbatim in `kept_pii`, so a benchmaxx
    build over it would quietly render the v7 mixture under another name.
    """
    wanted = MIXTURE_TEMPLATE_VERSIONS.get(mixture)
    if wanted is None:
        return
    for source in sources:
        manifest = templates_root / source / "manifest.json"
        version = (json.loads(manifest.read_text()).get("template_version")
                   if manifest.is_file() else None)
        if version != wanted:
            raise ValueError(
                f"The {mixture} mixture needs template_version {wanted} shards; "
                f"{manifest} records {version!r}"
            )


def build_template_profile_cache(
    *,
    cache_path: str | Path,
    templates_root: str | Path = DEFAULT_TEMPLATES_ROOT,
    sources: Sequence[str] = DEFAULT_TEMPLATE_SOURCES,
    language: str = DEFAULT_LANGUAGE,
    profile_root: str | Path = DEFAULT_SOURCE_ROOT,
    subsets: Sequence[str] = DEFAULT_SUBSETS,
    # Paired with no pool cache by default. A template cache is not built from
    # one -- the profiles are drawn from the raw pool under `profile_root` and
    # split by `validation_size`/`split_seed` here -- and nothing trained on a
    # template cache reads one: `regen/text_profile_ctc` is stock Qwen3 plus this
    # data, and evaluates on this cache's own validation split. Naming a cache
    # asks for the two to be checked to hold out the same profiles, which is
    # what a build whose model also draws profiles from that cache wants.
    profile_cache: str | Path | None = None,
    validation_size: int = DEFAULT_VALIDATION_SIZE,
    split_seed: int = DEFAULT_SPLIT_SEED,
    validation_percent: int = DEFAULT_VALIDATION_PERCENT,
    seed: int = DEFAULT_SEED,
    workers: int = 16,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    renders_per_document: int = DEFAULT_RENDERS_PER_DOCUMENT,
    upsample_factor: int = DEFAULT_UPSAMPLE_FACTOR,
    max_document_tokens: int = DEFAULT_MAX_DOCUMENT_TOKENS,
    limit_per_source: int | None = None,
    insert_ip: bool = False,
    sample_documents: int | None = None,
    mixture: str = MIXTURE_GENERATION,
    persons_root: str | Path | None = None,
    prefix_profiles: int = DEFAULT_PREFIX_PROFILES,
    force: bool = False,
    build_command: str = "bash bash_scripts/cache/precompute_template_profiles.bash",
) -> dict[str, Any]:
    """Build the template-profile cache and publish it atomically.

    ``persons_root`` reads each row the multiperson templates hold from there,
    with its order persons; ``prefix_profiles`` is how many target profiles
    every row's prefix carries.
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
    if isinstance(renders_per_document, bool) or int(renders_per_document) < 1:
        raise ValueError("renders_per_document must be a positive integer")
    if int(max_document_tokens) < 0:
        raise ValueError("max_document_tokens must be non-negative (0 disables the cap)")
    if sample_documents is not None and int(sample_documents) < 1:
        raise ValueError("sample_documents must be a positive integer")
    if mixture not in MIXTURES:
        raise ValueError(f"Unknown mixture {mixture!r}; known: {sorted(MIXTURES)}")
    if isinstance(prefix_profiles, bool) or int(prefix_profiles) < 1:
        raise ValueError("prefix_profiles must be a positive integer")
    # Before the tokenizer download and the minutes of materializing, so a cache
    # that names a pool cache which is not there refuses in a second.
    require_profile_cache(None if profile_cache is None else Path(profile_cache), subsets)
    templates_root = Path(templates_root).resolve()
    profile_root = Path(profile_root).resolve()
    destination = Path(cache_path).resolve()
    persons_root = None if persons_root is None else Path(persons_root).resolve()
    schema = MIXTURES[mixture].schema
    workers = max(1, int(workers))

    qwen = RegenTokenizer.from_pretrained(QWEN_REPOSITORY, revision=QWEN_REVISION,
                                          use_fast=True)
    shards_by_source = {source: template_shards(templates_root, source) for source in sources}
    require_template_version(templates_root, sources, mixture)
    arrow_schema = text_profile_arrow_schema()
    started = time.monotonic()
    selected = sample = None
    if sample_documents is not None:
        selected, eligible = sample_source_indices(
            shards_by_source, language=language, count=int(sample_documents), seed=int(seed))
        sample = {"count": int(sample_documents), "eligible": eligible}
        print(f"Sampled {len(selected):,} of {eligible:,} eligible templates", flush=True)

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
            "renders_per_document": int(renders_per_document),
            "upsample_factor": int(upsample_factor),
            "max_document_tokens": int(max_document_tokens),
            "insert_ip": bool(insert_ip),
            "mixture": mixture,
            "prefix_profiles": int(prefix_profiles),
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
                    raise RuntimeError(
                        f"Results out of order: expected chunk {expected_chunk}, "
                        f"got {chunk_index}"
                    )
                expected_chunk += 1
                counts.update(chunk_counts)
                for split in SPLITS:
                    for key, value in chunk_maxima[split].items():
                        maxima[split][key] = max(maxima[split].get(key, 0), value)
                    if records[split]:
                        writers[split].write_batch(
                            pa.RecordBatch.from_pylist(records[split], schema=arrow_schema)
                        )
                        written[split] += len(records[split])
                bar.update(sum(len(records[split]) for split in SPLITS)
                           + sum(value for key, value in chunk_counts.items()
                                 if key.startswith("skipped_")))

        chunks = iter_template_chunks(shards_by_source, language=language,
                                      chunk_size=int(chunk_size), limit=limit_per_source,
                                      selected=selected, persons_root=persons_root)
        try:
            with bar:
                if workers == 1:
                    _init_worker(worker_config)
                    consume(map(render_chunk, chunks))
                else:
                    process_pool = get_context("spawn").Pool(
                        processes=workers, initializer=_init_worker, initargs=(worker_config,)
                    )
                    try:
                        consume(bounded_imap(process_pool, render_chunk, chunks,
                                             window=workers * 2))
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

        languages = sorted({
            key.split("documents_language_", 1)[1] for key in counts
            if "documents_language_" in key
        })
        manifest = _manifest(
            counts=counts, maxima=maxima, written=written, languages=languages, qwen=qwen,
            schema=schema, templates_root=templates_root, profile_root=profile_root,
            language=language, shards_by_source=shards_by_source, pool=pool,
            cache_manifests=cache_manifests, seed=seed, validation_size=validation_size,
            split_seed=split_seed, validation_percent=validation_percent,
            renders_per_document=renders_per_document, upsample_factor=upsample_factor,
            max_document_tokens=max_document_tokens, limit_per_source=limit_per_source,
            insert_ip=insert_ip, sample=sample, build_command=build_command,
            mixture=mixture, persons_root=persons_root, prefix_profiles=prefix_profiles,
        )
        refused = {
            subset: entry["unparseable"] / entry["draws"]
            for subset, entry in manifest["address_parse"].items()
            if entry["draws"]
            and entry["unparseable"] / entry["draws"] > MAX_UNPARSEABLE_ADDRESS_SHARE
        }
        if refused:
            raise RuntimeError(
                "The pool's addresses no longer have the shape `split_address` reads: "
                + "; ".join(f"{subset} {share:.3%} unparseable"
                            for subset, share in sorted(refused.items()))
                + f" (at most {MAX_UNPARSEABLE_ADDRESS_SHARE:.1%} allowed). Every street, "
                "building number and address shape is rendered from those parts, so this "
                "would silently drop the rows it cannot cut."
            )
        write_json(staging / CACHE_MANIFEST_FILENAME, manifest)

    total = sum(written.values())
    elapsed = time.monotonic() - started
    print(
        f"{total:,} rows ({written['train']:,} train / {written['validation']:,} validation), "
        f"{sum(manifest['skipped'].values()):,} templates skipped, in {elapsed / 60:.1f} min "
        f"-> {destination}",
        flush=True,
    )
    return manifest


__all__ = [
    "DEFAULT_CACHE_ROOT",
    "DEFAULT_MAX_DOCUMENT_TOKENS",
    "DEFAULT_PREFIX_PROFILES",
    "DEFAULT_UPSAMPLE_FACTOR",
    "MIXTURE_GENERATION",
    "build_template_profile_cache",
    "cache_directory_name",
    "render_chunk",
]
