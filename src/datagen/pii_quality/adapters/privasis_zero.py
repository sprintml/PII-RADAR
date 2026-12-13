"""Adapter for `nvidia/Privasis-Zero`: the full corpus and the `hard` / `vanilla` eval configs.

Attribute mode reads profile and event attributes only, never the record text; span mode reads the
eval configs' `original_record` with the character-offset spans of `other_sanitization_details`.
`profile.citizenship` pins the region.
"""

from __future__ import annotations

import ast
import json
from collections.abc import Iterator, Mapping
from pathlib import Path

from ...common.countries import region_from_country_name
from ...common.hf_data import hf_dataset_files, iter_parquet_rows
from ...common.labels import THIRD_PARTY_LABEL_BY_SUFFIX

from .base import GOLD, IGNORE, BaseAdapter, RawDocument, RawSpan, in_shard

REPO_ID = "nvidia/Privasis-Zero"
CORPUS_CONFIG = "corpus"
EVAL_CONFIGS = ("hard", "vanilla")
ATTRIBUTE_MODE = "attributes"
SPAN_MODE = "spans"
# Everything except the generated-prose columns.
ATTRIBUTE_COLUMNS = ("id", "profile", "attributes", "record_tags")
SPAN_COLUMNS = (
    "id", "profile", "original_record", "annotated_attributes", "other_sanitization_details", "record_type",
    "record_tags", "generator_model",
)
PROFILE_SECTION = "profile"
EVENT_SECTION = "event"

# Profile keys that are not PII values to validate.
PROFILE_SKIP_KEYS = frozenset({"morality_level", "income_class", "native_language", "marital_status", "citizenship"})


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
    return PROFILE_SECTION if isinstance(profile, Mapping) and key in profile else EVENT_SECTION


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
        for entry in entries if isinstance(entries, list) else ():
            nested = entry.get("spans") if isinstance(entry, Mapping) else None
            for candidates in nested.values() if isinstance(nested, Mapping) else ():
                for candidate in candidates if isinstance(candidates, list) else ():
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
                    extra = {
                        "section": section_of(key, annotated),
                        "sanitization_option": str(candidate.get("sanitization_option") or ""),
                    }
                    spans.append(RawSpan(label=key, value=value, start=start, end=end, extra=extra))
    spans.sort(key=lambda span: (span.start or 0, span.end or 0, span.label))
    return spans, dropped


class PrivasisZeroAdapter(BaseAdapter):
    """Streams profile/event attributes (corpus) or offset spans over `original_record` (eval configs)."""

    name = "privasis_zero"

    def __init__(
        self,
        *,
        mode: str = ATTRIBUTE_MODE,
        config: str = CORPUS_CONFIG,
        split: str = "test",
        corpus_path: str | Path | None = None,
    ) -> None:
        if mode not in (ATTRIBUTE_MODE, SPAN_MODE):
            raise ValueError(f"mode must be {ATTRIBUTE_MODE!r} or {SPAN_MODE!r}, got {mode!r}")
        if config != CORPUS_CONFIG and config not in EVAL_CONFIGS:
            raise ValueError(f"config must be {CORPUS_CONFIG!r} or one of {EVAL_CONFIGS}, got {config!r}")
        if mode == SPAN_MODE and config == CORPUS_CONFIG:
            raise ValueError("span mode needs an eval config (hard / vanilla); the corpus ships no offsets")
        self.mode = mode
        self.config = config
        self.split = split
        self.corpus_path = Path(corpus_path) if corpus_path else None

    def _iter_all(self, *, num_shards: int, shard_index: int) -> Iterator[RawDocument]:
        if self.corpus_path is not None:
            paths = [self.corpus_path]
        else:
            # Eval files are `hard_test.parquet` and friends; the hub spells the validation split `valid`.
            filename = "corpus.parquet" if self.config == CORPUS_CONFIG else f"{self.config}_{self.split}.parquet"
            paths = hf_dataset_files(REPO_ID, pattern=filename)
        rows = iter_parquet_rows(paths, columns=SPAN_COLUMNS if self.mode == SPAN_MODE else ATTRIBUTE_COLUMNS)
        for index, row in in_shard(rows, num_shards=num_shards, shard_index=shard_index):
            profile = _as_mapping(row.get("profile"))
            # The `profile` column nests the real profile under a `profile` key.
            if isinstance(profile.get("profile"), Mapping):
                profile = profile["profile"]
            citizenship = str(profile.get("citizenship", ""))
            region = region_from_country_name(citizenship or None)
            if self.mode == SPAN_MODE:
                yield self._eval_document(row, index, region, citizenship)
                continue
            yield RawDocument(
                dataset=self.name,
                record_id=str(row.get("id", index)),
                text=None,
                spans=(*_profile_spans(profile), *_attribute_spans(_as_mapping(row.get("attributes")))),
                language=None,
                region=region,
                extra={"citizenship": citizenship},
            )

    def _eval_document(
        self, row: Mapping[str, object], index: int, region: str | None, citizenship: str
    ) -> RawDocument:
        text = str(row.get("original_record") or "")
        details = _as_mapping(row.get("other_sanitization_details"))
        spans, _ = eval_spans(text, details, _as_mapping(row.get("annotated_attributes")))
        return RawDocument(
            dataset=self.name,
            record_id=str(row.get("id", index)),
            text=text,
            split=self.split,
            spans=tuple(spans),
            language="en",
            region=region,
            extra={
                "config": self.config,
                "citizenship": citizenship,
                "record_type": str(row.get("record_type") or ""),
                "record_tags": str(row.get("record_tags") or ""),
                "generator_model": str(row.get("generator_model") or ""),
            },
        )


def _profile_spans(profile: Mapping[str, object]) -> Iterator[RawSpan]:
    for key, value in profile.items():
        if key not in PROFILE_SKIP_KEYS and value not in (None, "", []):
            yield RawSpan(label=key, value=str(value), annotation_set=GOLD)


def _attribute_spans(attributes: Mapping[str, object]) -> Iterator[RawSpan]:
    """Walk the per-section attribute map; event-section keys ending in `_email`, `_phone`, ... are third-party PII,
    not the subject's, and become ignore spans."""
    for section, payload in attributes.items():
        if not isinstance(payload, Mapping):
            continue
        for key, value in payload.items():
            if value in (None, "", []) or not isinstance(value, (str, int, float)):
                continue
            third_party = section != "profile" and any(key.endswith(suffix) for suffix in THIRD_PARTY_LABEL_BY_SUFFIX)
            yield RawSpan(label=key, value=str(value), annotation_set=IGNORE if third_party else GOLD)
