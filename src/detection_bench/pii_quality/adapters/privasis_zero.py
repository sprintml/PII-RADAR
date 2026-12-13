"""Adapter for the `hard` / `vanilla` eval configs of `nvidia/Privasis-Zero`.

Reads each row's `original_record` with the character-offset spans of `other_sanitization_details`;
`profile.citizenship` pins the region.
"""

from __future__ import annotations

import ast
import json
from collections.abc import Iterator, Mapping

from ...common.countries import region_from_country_name
from ...common.hf_data import hf_dataset_files, iter_parquet_rows
from .base import BaseAdapter, RawDocument, RawSpan

REPO_ID = "nvidia/Privasis-Zero"
EVAL_CONFIGS = ("hard", "vanilla")
SPAN_MODE = "spans"
SPAN_COLUMNS = (
    "id",
    "profile",
    "original_record",
    "annotated_attributes",
    "other_sanitization_details",
    "record_type",
    "record_tags",
    "generator_model",
)
PROFILE_SECTION = "profile"
EVENT_SECTION = "event"


def _as_mapping(raw: object) -> Mapping[str, object]:
    """Parquet stores these nested objects as JSON strings."""
    if isinstance(raw, Mapping):
        return raw
    if not raw:
        return {}
    try:
        parsed = json.loads(str(raw))
    except (ValueError, TypeError):
        return {}
    return parsed if isinstance(parsed, Mapping) else {}


def _unwrap_profile(payload: Mapping[str, object]) -> Mapping[str, object]:
    """The `profile` column nests the real profile under a `profile` key."""
    inner = payload.get("profile")
    return inner if isinstance(inner, Mapping) else payload


def attr_type_key(raw: object) -> str:
    """`attr_type` is a key string, or a (possibly stringified) list of keys such as `"['full_name']"`."""
    if isinstance(raw, (list, tuple)):
        return ",".join(str(item) for item in raw if item not in (None, ""))
    text = str(raw or "").strip()
    if text.startswith("[") and text.endswith("]"):
        try:
            literal = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return text
        if isinstance(literal, (list, tuple)):
            return attr_type_key(list(literal))
    return text


def section_of(key: str, annotated: Mapping[str, object]) -> str:
    """Whether an attribute key names the subject (`profile`) or the scenario (`event`)."""
    profile = annotated.get(PROFILE_SECTION)
    if isinstance(profile, Mapping) and key in profile:
        return PROFILE_SECTION
    return EVENT_SECTION


def eval_spans(
    record_text: str, details: Mapping[str, object], annotated: Mapping[str, object]
) -> tuple[list[RawSpan], int]:
    """Gold spans of one eval row, deduplicated on `(start, end, key)`, plus the count of spans whose
    `location` did not reproduce `span` inside the record and were dropped.

    Offsets in `sanitized_sequences_by_attribute` index the whole `original_record`, not the
    decomposed segment they are listed under.
    """
    by_attribute = details.get("sanitized_sequences_by_attribute")
    if not isinstance(by_attribute, Mapping):
        return [], 0
    spans: list[RawSpan] = []
    seen: set[tuple[int, int, str]] = set()
    dropped = 0
    for entries in by_attribute.values():
        if not isinstance(entries, list):
            continue
        for entry in entries:
            nested = entry.get("spans") if isinstance(entry, Mapping) else None
            if not isinstance(nested, Mapping):
                continue
            for candidates in nested.values():
                if not isinstance(candidates, list):
                    continue
                for candidate in candidates:
                    if not isinstance(candidate, Mapping):
                        continue
                    location = candidate.get("location")
                    value = str(candidate.get("span") or "")
                    if not (isinstance(location, (list, tuple)) and len(location) == 2 and value):
                        dropped += 1
                        continue
                    start, end = int(location[0]), int(location[1])
                    if record_text[start:end] != value:
                        dropped += 1
                        continue
                    key = attr_type_key(candidate.get("attr_type"))
                    if (start, end, key) in seen:
                        continue
                    seen.add((start, end, key))
                    spans.append(
                        RawSpan(
                            label=key,
                            value=value,
                            start=start,
                            end=end,
                            extra={
                                "section": section_of(key, annotated),
                                "sanitization_option": str(candidate.get("sanitization_option") or ""),
                            },
                        )
                    )
    spans.sort(key=lambda span: (span.start, span.end, span.label))
    return spans, dropped


class PrivasisZeroAdapter(BaseAdapter):
    """Streams the offset spans over `original_record` of one eval config and split."""

    name = "privasis_zero"

    def __init__(self, *, mode: str, config: str, split: str = "test") -> None:
        if mode != SPAN_MODE:
            raise ValueError(f"mode must be {SPAN_MODE!r}, got {mode!r}")
        if config not in EVAL_CONFIGS:
            raise ValueError(f"config must be one of {EVAL_CONFIGS}, got {config!r}")
        self.config = config
        self.split = split
        self.dropped_spans = 0

    def _iter_all(self) -> Iterator[RawDocument]:
        # `hard_test.parquet` and friends; the hub spells the validation split `valid`.
        paths = hf_dataset_files(REPO_ID, pattern=f"{self.config}_{self.split}.parquet")
        for index, row in enumerate(iter_parquet_rows(paths, columns=SPAN_COLUMNS)):
            text = str(row.get("original_record") or "")
            profile = _unwrap_profile(_as_mapping(row.get("profile")))
            annotated = _as_mapping(row.get("annotated_attributes"))
            spans, dropped = eval_spans(text, _as_mapping(row.get("other_sanitization_details")), annotated)
            self.dropped_spans += dropped
            yield RawDocument(
                dataset=self.name,
                record_id=str(row.get("id", index)),
                text=text,
                split=self.split,
                spans=tuple(spans),
                language="en",
                region=region_from_country_name(str(profile.get("citizenship", "")) or None),
                extra={
                    "config": self.config,
                    "citizenship": str(profile.get("citizenship", "")),
                    "record_type": str(row.get("record_type") or ""),
                    "record_tags": str(row.get("record_tags") or ""),
                    "generator_model": str(row.get("generator_model") or ""),
                },
            )
