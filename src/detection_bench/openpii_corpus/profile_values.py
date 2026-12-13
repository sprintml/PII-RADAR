"""The ground-truth PII values of the profile behind a scrubbed story, where they occur in its text, and which of
them a scrubber's mask covers."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

from ..common.email_forms import email_variants, strip_email_variant_suffix
from ..common.jsonl import read_jsonl
from ..common.labels import FIELD_BY_PII_TYPE
from ..common.paths import (
    MOCKAROO_ENGLISH_PROFILES_PATH,
    OURS_META_BY_GROUP,
    PROFILES_DIR,
    RANDOM_SPLIT_DIR_NAME,
)
from ..common.text import digit_pattern, match_view

TypedValue = tuple[str, str]


OURS_META_BY_SPLIT_SUFFIX = {
    "english": OURS_META_BY_GROUP["english"],
    "multilingual": OURS_META_BY_GROUP["non_english"],
    "olmo": PROFILES_DIR / "ours_olmo.json",
}
NUMERIC_TYPES = frozenset({"PHONE", "CREDIT_CARD"})

MASK_TOKEN_RE = re.compile(r"\[MASKED_([A-Z_]+)\]")


def date_variants(iso_date: str) -> tuple[str, ...]:
    """Render an ISO YYYY-MM-DD date in the formats the fill pipelines may have used."""
    match = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", iso_date)
    if match is None:
        return (iso_date,) if iso_date else ()
    year, month, day = match.groups()
    return (iso_date, *(separator.join((day, month, year)) for separator in ("-", ".", "/")))


def _contact_profile_values(profile: Mapping[str, object]) -> tuple[TypedValue, ...]:
    values: list[TypedValue] = []
    for pii_type, field in FIELD_BY_PII_TYPE.items():
        value = str(profile.get(field) or "").strip()
        if not value:
            continue
        if pii_type == "EMAIL":
            values.extend(("EMAIL", variant) for variant in email_variants(value))
        else:
            values.append((pii_type, value))
    return tuple(values)


def _nested_field(profile: Mapping[str, object], key: str, field: str) -> str:
    inner = profile.get(key) or {}
    return str(inner.get(field) or "") if isinstance(inner, Mapping) else ""


def _ours_profile_values(profile: Mapping[str, object]) -> tuple[TypedValue, ...]:
    flat_fields: tuple[TypedValue, ...] = (
        ("NAME", str(profile.get("name") or "")),
        ("PHONE", str(profile.get("phone_number") or "")),
        ("IP", str(profile.get("public_ipv4") or "")),
        ("CREDIT_CARD", _nested_field(profile, "credit_card", "number")),
        ("CITY", _nested_field(profile, "birth_place", "city")),
    )
    values = [(pii_type, value.strip()) for pii_type, value in flat_fields if value.strip()]
    values.extend(("EMAIL", variant) for variant in email_variants(str(profile.get("email") or "")))
    birthdate = str(profile.get("birthdate") or "").strip()
    values.extend(("DATE", variant) for variant in date_variants(birthdate))
    return tuple(values)


def _contact_name_tokens(profile: Mapping[str, object]) -> tuple[str, ...]:
    raw = (
        profile.get("given_name"),
        profile.get("first_name"),
        profile.get("last_name"),
        profile.get("name"),
    )
    tokens = [token for field in raw if field for token in str(field).split()]
    return tuple(dict.fromkeys(token for token in tokens if len(token) >= 3))


def resolve_gt_source(scrubbed_path: Path) -> Path:
    """Ground-truth profile source for a scrubbed/metadata file, resolved from its path.

    `external` and `random_split` map to the contact-profiles JSONL of the split name; `ours` to the
    story metadata (full_meta / ours_olmo); `mock` to the mock profiles file.
    """
    dataset_dir = scrubbed_path.parent.name
    split = strip_email_variant_suffix(scrubbed_path.stem.rsplit(".", 1)[0])
    if dataset_dir in ("external", RANDOM_SPLIT_DIR_NAME):
        return PROFILES_DIR / f"{split}.jsonl"
    if dataset_dir == "ours":
        suffix = split.rsplit("_", 1)[-1]
        if suffix in OURS_META_BY_SPLIT_SUFFIX:
            return OURS_META_BY_SPLIT_SUFFIX[suffix]
    if dataset_dir == "mock":
        return MOCKAROO_ENGLISH_PROFILES_PATH
    raise ValueError(f"No ground-truth profile source known for {scrubbed_path}")


def load_gt_by_user_id(scrubbed_path: Path) -> Mapping[str, dict[str, tuple]]:
    source = resolve_gt_source(scrubbed_path)
    return _load_gt_from_source(source, source.stat().st_mtime_ns)


@lru_cache(maxsize=8)
def _load_gt_from_source(source: Path, mtime_ns: int) -> Mapping[str, dict[str, tuple]]:
    del mtime_ns  # Cache-key component only: a changed source file must miss the cache.
    if source.suffix == ".jsonl":
        profiles = {str(profile["profile_id"]): profile for profile in read_jsonl(source)}
        values_of = _contact_profile_values
    else:
        with source.open(encoding="utf-8") as handle:
            profiles = {str(user_id): profile for user_id, profile in json.load(handle).items()}
        values_of = _ours_profile_values
    return MappingProxyType({
        user_id: {"values": values_of(profile), "name_tokens": _contact_name_tokens(profile)}
        for user_id, profile in profiles.items()
    })


def value_spans(text: str, pii_type: str, value: str, *, view: str | None = None) -> list[tuple[int, int]]:
    """Every occurrence of `value` in `text`, as spans over `text`.

    `view` is a precomputed `match_view(text)`, so the fold is not recomputed per value.
    """
    haystack = match_view(text) if view is None else view
    needle = match_view(value)
    spans: list[tuple[int, int]] = []
    start = haystack.find(needle)
    while start != -1:
        spans.append((start, start + len(needle)))
        # Resume after the whole match, so a self-overlapping value yields one hit per disjoint occurrence.
        start = haystack.find(needle, start + len(needle))
    if not spans and pii_type in NUMERIC_TYPES:
        pattern = digit_pattern(needle)
        if pattern is not None:
            spans = [match.span() for match in pattern.finditer(haystack)]
    return spans


def gt_occurrences(text: str, values: Iterable[TypedValue]) -> list[tuple[str, int, int]]:
    """Every occurrence span of every GT value in the (unscrubbed) filled text."""
    return list(_gt_occurrences(text, tuple((str(pii_type), str(value)) for pii_type, value in values)))


# The occurrences depend on the original text and the gold values only, and a copy-threshold sweep asks for them
# once per threshold on the same record; the LRU is sized for the records in flight, not for a corpus.
@lru_cache(maxsize=256)
def _gt_occurrences(text: str, values: tuple[TypedValue, ...]) -> tuple[tuple[str, int, int], ...]:
    view = match_view(text)
    return tuple(
        (pii_type, start, end)
        for pii_type, value in values
        for start, end in value_spans(text, pii_type, value, view=view)
    )


def overlapping_pii_type(pii_spans: Sequence[tuple[str, int, int]], start: int, end: int) -> str | None:
    """The PII type whose occurrence overlaps `[start, end)` the most, or None."""
    best_type: str | None = None
    best_overlap = 0
    for pii_type, pii_start, pii_end in pii_spans:
        if pii_end <= start or pii_start >= end:
            continue
        overlap = min(end, pii_end) - max(start, pii_start)
        if overlap > best_overlap:
            best_type, best_overlap = pii_type, overlap
    return best_type


def mask_spans_in_filled(scrubbed_text: str, filled_text: str) -> list[tuple[str, int, int]] | None:
    """The `(mask type, start, end)` span of `filled_text` each `[MASKED_X]` replaced, or None if they do not align."""
    parts = MASK_TOKEN_RE.split(scrubbed_text)
    literals, mask_types = parts[0::2], parts[1::2]
    if not mask_types:
        return [] if filled_text == scrubbed_text else None
    if not filled_text.startswith(literals[0]) or not filled_text.endswith(literals[-1]):
        return None

    # Latest start at which each literal can sit and still leave room for the ones after it. An
    # empty literal inherits its successor's bound, which is what makes it placeable anywhere.
    latest = [0] * len(literals)
    latest[-1] = len(filled_text) - len(literals[-1])
    for index in range(len(literals) - 2, -1, -1):
        latest[index] = filled_text.rfind(literals[index], 0, latest[index + 1])
        if latest[index] == -1:
            return None

    spans: list[tuple[str, int, int]] = []
    cursor = len(literals[0])
    last = len(literals) - 1
    for index, mask_type in enumerate(mask_types, start=1):
        literal = literals[index]
        start = latest[last] if index == last else filled_text.find(literal, cursor)
        if start < cursor or start > latest[index]:
            return None
        spans.append((mask_type, cursor, start))
        cursor = start + len(literal)
    return spans if cursor == len(filled_text) else None
