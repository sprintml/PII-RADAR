from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

from ..common.email_forms import (  # noqa: F401
    AT_TOKEN_BY_STYLE,
    EMAIL_VARIANT_SUFFIXES,
    email_variants,
    strip_email_variant_suffix,
)
from ..common.jsonl import read_jsonl
from ..common.labels import FIELD_BY_PII_TYPE  # noqa: F401
from ..common.paths import (  # noqa: F401
    MOCKAROO_ENGLISH_PROFILES_PATH,
    OURS_META_BY_GROUP,
    PROFILES_DIR,
    RANDOM_SPLIT_DIR_NAME,
)
from ..common.text import MATCH_TABLE, digit_pattern, match_view  # noqa: F401

TypedValue = tuple[str, str]


OURS_META_BY_SPLIT_SUFFIX = {
    "english": OURS_META_BY_GROUP["english"],
    "multilingual": OURS_META_BY_GROUP["non_english"],
    "olmo": PROFILES_DIR / "ours_olmo.json",
}
NUMERIC_TYPES = frozenset({"PHONE", "CREDIT_CARD"})

MASK_TOKEN_RE = re.compile(r"\[MASKED_([A-Z_]+)\]")

_DATE_VARIANT_SEPARATORS = ("-", ".", "/")

def date_variants(iso_date: str) -> tuple[str, ...]:
    """Render an ISO YYYY-MM-DD date in the formats the fill pipelines may have used."""
    match = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", iso_date.strip())
    if match is None:
        return (iso_date.strip(),) if iso_date.strip() else ()
    year, month, day = match.groups()
    variants = [iso_date.strip()]
    variants.extend(sep.join((day, month, year)) for sep in _DATE_VARIANT_SEPARATORS)
    return tuple(dict.fromkeys(variants))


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


def _ours_profile_values(profile: Mapping[str, object]) -> tuple[TypedValue, ...]:
    credit_card = profile.get("credit_card") or {}
    birth_place = profile.get("birth_place") or {}
    flat_fields: tuple[TypedValue, ...] = (
        ("NAME", str(profile.get("name") or "")),
        ("PHONE", str(profile.get("phone_number") or "")),
        ("IP", str(profile.get("public_ipv4") or "")),
        (
            "CREDIT_CARD",
            (
                str(credit_card.get("number") or "")
                if isinstance(credit_card, Mapping)
                else ""
            ),
        ),
        (
            "CITY",
            (
                str(birth_place.get("city") or "")
                if isinstance(birth_place, Mapping)
                else ""
            ),
        ),
    )
    values = [
        (pii_type, value.strip()) for pii_type, value in flat_fields if value.strip()
    ]
    email = str(profile.get("email") or "")
    values.extend(("EMAIL", variant) for variant in email_variants(email))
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


def record_user_id(record: Mapping[str, object], line_no: int) -> str:
    """The id a scrubbed record is joined to its profile by: `user_id`, else `sample_id`, else its line."""
    return str(record.get("user_id") or record.get("sample_id") or line_no)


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
    gt: dict[str, dict[str, tuple]] = {}
    if source.suffix == ".jsonl":
        for profile in read_jsonl(source):
            gt[str(profile["profile_id"])] = {
                "values": _contact_profile_values(profile),
                "name_tokens": _contact_name_tokens(profile),
            }
    else:
        with source.open(encoding="utf-8") as handle:
            meta = json.load(handle)
        for user_id, profile in meta.items():
            gt[str(user_id)] = {
                "values": _ours_profile_values(profile),
                "name_tokens": _contact_name_tokens(profile),
            }
    return MappingProxyType(gt)


def value_spans(
    text: str, pii_type: str, value: str, *, view: str | None = None
) -> list[tuple[int, int]]:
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


def gt_occurrences(
    text: str, values: Iterable[TypedValue]
) -> list[tuple[str, int, int]]:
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


def mask_spans_in_filled(
    scrubbed_text: str, filled_text: str
) -> list[tuple[str, int, int]] | None:
    parts = MASK_TOKEN_RE.split(scrubbed_text)
    literals, mask_types = parts[0::2], parts[1::2]
    if not mask_types:
        return [] if filled_text == scrubbed_text else None
    if not filled_text.startswith(literals[0]) or not filled_text.endswith(
        literals[-1]
    ):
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


def assert_gt_coverage(
    user_ids: Sequence[str], gt_by_user_id: Mapping[str, object], source: str
) -> None:
    missing = [user_id for user_id in user_ids if user_id not in gt_by_user_id]
    assert (
        not missing
    ), f"{len(missing)} user_ids missing from {source} (e.g. {missing[:5]})"
