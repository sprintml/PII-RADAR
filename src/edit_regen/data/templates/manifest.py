"""What a template cache records about itself: its manifest.

The manifest is the whole contract: what was read, what was drawn, what was
written and what was dropped, so a cache can be accepted or refused without
rebuilding it. Its policy strings describe the mixture the build rendered and
are part of what a cache says; they change only with the rendering itself.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.datagen.templates.span_rules import (
    ADDRESS_SUBPART_WORDS,
    BIRTH_CUE_STEMS,
    BIRTH_CUE_SUBSTRING_LANGUAGES,
    BIRTH_CUE_TRAILING_WINDOW,
    BIRTH_CUE_UNIVERSAL_STEMS,
    BIRTH_CUE_WINDOW,
)
from src.edit_regen.config.arguments import QWEN_REPOSITORY, QWEN_REVISION

from ..cache_utils import source_identity, tokenizer_fingerprint
from ..contracts import COMPOSED_FIELDS, DERIVED_FIELDS, MIXTURES
from ..profiles.address_parts import STREET_LINE_ORDERS
from ..profiles.serialization import PROFILE_PREFIX_SEPARATOR
from ..profiles.source import SPLITS
from ..profiles.synthesis import (
    ALPHANUMERIC_POSTCODE_LAYOUTS,
    ALPHANUMERIC_POSTCODE_SHARE,
    POSTCODE_LETTERS,
    render_row_normalizer,
)
from .addresses import ADDRESS_SHAPES, COUNTRY_SHORTEN_SHARE, STATE_SHORTEN_SHARE
from .dataset import TEMPLATE_ALGORITHM, TEMPLATE_SCHEMA_VERSION
from .dates import NUMERIC_FORMATS, language_formats
from .insertion import MIN_WORDS_FROM_PII
from .planning import KEPT_FIELDS, span_fields
from .subdivisions import SUBDIVISION_CODES, SUBDIVISION_TYPE_PREFIXES


def build_manifest(*, counts: Counter, maxima: Mapping[str, Mapping[str, int]],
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
    """The manifest of one finished build, from its options and its workers' tallies."""
    return {
        "complete": True,
        "schema_version": TEMPLATE_SCHEMA_VERSION,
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
        "input_layout": _input_layout(prefix_profiles),
        "profile_schema": schema.name,
        "profile_keys": list(schema.keys),
        "profile_serialization": schema.serialization,
        "templates": {
            "root": str(templates_root),
            "language": language,
            "possible_leak": False,
            "personas": _personas(persons_root, prefix_profiles),
            "persons_root": None if persons_root is None else str(persons_root),
            "persons_shards": None if persons_root is None else {
                source: [source_identity(persons_root / source / "parquet" / path.name,
                                         include_hash=True) for path in shards]
                for source, shards in shards_by_source.items()
            },
            "span_fields": span_fields(MIXTURES[mixture].taxonomy),
            "kept_fields": KEPT_FIELDS,
            "renders_per_document": int(renders_per_document),
            **_address_policy(),
            **_date_policy(languages),
            "limit_per_source": limit_per_source,
            "sample_documents": _sample_documents(sample),
            "ip_insertion": _ip_insertion(insert_ip),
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
        "profile_sampling": _profile_sampling(renders_per_document),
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
        "statistics": _statistics(counts, maxima),
        "address_parse": _address_parse(counts),
        "upsample_factor": int(upsample_factor),
        "max_required_upsample_factor": max(
            (maxima[split].get("max_required_upsample_factor", 0) for split in SPLITS),
            default=0,
        ),
    }


def _statistics(counts: Counter, maxima: Mapping[str, Mapping[str, int]]) -> dict[str, Any]:
    """Each split's tallies (counted as ``<split>/<key>``) and its maxima."""
    return {
        split: {
            **{key[len(split) + 1:]: int(value) for key, value in sorted(counts.items())
               if key.startswith(f"{split}/")},
            **maxima[split],
        }
        for split in SPLITS
    }


def _address_parse(counts: Counter) -> dict[str, dict[str, int]]:
    """Address draws and the ones that would not cut, per pool subset.

    The draws are made per document, not per split, so they are reported once
    for the build rather than under either split.
    """
    return {
        subset: {
            "draws": int(counts[f"address_draws_{subset}"]),
            "unparseable": int(counts[f"unparseable_address_{subset}"]),
        }
        for subset in sorted(key[len("address_draws_"):] for key in counts
                             if key.startswith("address_draws_"))
    }


def _input_layout(prefix_profiles: int) -> str:
    if int(prefix_profiles) == 1:
        return (
            "the target profile in Qwen tokens, one EOS, then the document and "
            "its EOS; labels -100 over the profile and its EOS; edit_spans and "
            "pii_positions in document coordinates"
        )
    return (
        f"{int(prefix_profiles)} target profiles in Qwen tokens, joined by "
        f"{PROFILE_PREFIX_SEPARATOR!r} in person order, one EOS, then the "
        "document and its EOS; labels -100 over the prefix and its EOS; "
        "edit_spans and pii_positions in document coordinates; "
        "input_profile_id and label_profile_id join the source and the "
        "prefix identities with '|'"
    )


def _personas(persons_root: Path | None, prefix_profiles: int) -> str:
    if persons_root is None:
        return (
            "every document is read as one person's: a mapped placeholder is "
            "an edit whichever persona the corpus attributed it to, so the "
            "people a template tells apart share the source profile in the "
            "input and the target profile in the target"
        )
    return (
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
    )


def _address_policy() -> dict[str, Any]:
    """How an address reaches a document: its parts, shapes and short forms."""
    return {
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
    }


def _date_policy(languages: Sequence[str]) -> dict[str, Any]:
    """How a birth date is written, and when a DATE placeholder is one."""
    return {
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
    }


def _sample_documents(sample: Mapping[str, int] | None) -> dict[str, Any] | None:
    if sample is None:
        return None
    return {
        **sample,
        "policy": (
            "a uniform draw without replacement over every leak-free row of "
            "the build's language across all its sources, seeded by the "
            "build seed; the split is still each template's own, so the "
            "validation rows are held-out templates; a drawn template the build then skips is not "
            "replaced, so the split counts fall short of the draw by the "
            "skipped counts"
        ),
    }


def _ip_insertion(insert_ip: bool) -> dict[str, str] | None:
    if not insert_ip:
        return None
    return {
        "policy": (
            "one ip_address slot per document, added before profiles are "
            "drawn in front of a word drawn uniformly over the words at least "
            f"{MIN_WORDS_FROM_PII} words clear of every other slot, with a "
            "space after it and no label or bracket pointing at it; rendered "
            "from both profiles, so it is an edit (statistics.ip_inserted); a "
            "template with no such word is skipped (skipped.no_ip_position)"
        ),
    }


def _profile_sampling(renders_per_document: int) -> str:
    return (
        "independent uniform draws over every subset of the pool split matching "
        "the document's split, conditioned only on the required fields being "
        "stated; distinct identities; no length filtering"
    ) + ("" if int(renders_per_document) == 1 else
         f"; drawn afresh for each of the {int(renders_per_document)} renders of "
         "a template, which share nothing but the document")


__all__ = ["build_manifest"]
