import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from ..common.value_patterns import (  # noqa: F401
    AGE_RE,
    BUILDINGNUM_RE,
    CREDITCARD_DIGIT_RANGE,
    CREDITCARD_RE,
    EMAIL_RE,
    ASCII_LETTERS,
    HYPHEN_EQUIVALENTS,
    IDENTIFIER_RE,
    LETTERS_BY_SCRIPT,
    MAX_AGE_VALUE,
    MAX_PHONE_DIGITS,
    MIN_PHONE_DIGITS,
    NORMALIZATION_TABLE,
    SPACE_EQUIVALENTS,
    TELEPHONE_RE,
    ZERO_WIDTH,
    ZIPCODE_RE,
    has_artifacts,
    letters_for,
    normalize_text,
)
from .constants import (
    ARTIFACT_PATTERNS,
    FILLER_LABELS,
    MIN_FILLER_POOL_SIZE,
    MIN_UNIQUE_POOL_SIZE,
    NAME_LABELS,
    TARGET_LABELS,
    UNIQUE_LABELS,
)


IDENTIFIER_LABELS = frozenset(
    {"SOCIALNUM", "PASSPORTNUM", "DRIVERLICENSENUM", "IDCARDNUM", "TAXNUM"}
)
MAX_PLACE_LENGTH = 60

# DATE is excluded: birthdates are always derived from AGE, so a DATE pool would never be drawn from.
POOL_LABELS_TO_KEEP = frozenset(
    {*NAME_LABELS, *(label for label in TARGET_LABELS if label != "DATE")}
)


def _clean_given_name(value: str, letters: str) -> str | None:
    return value if re.fullmatch(rf"[{letters}][{letters}'\-]*", value) else None


def _clean_surname(value: str, letters: str) -> str | None:
    token = rf"[{letters}][{letters}'\-]*"
    return value if re.fullmatch(rf"{token}(?: {token})?", value) else None


def _clean_place(value: str, letters: str, allow_digits: bool) -> str | None:
    value = re.sub(r"\s+", " ", value)
    digits = "0-9" if allow_digits else ""
    if not re.fullmatch(rf"[{letters}{digits}][{letters}{digits} .'\-]*", value):
        return None
    return value if 2 <= len(value) <= MAX_PLACE_LENGTH else None


def clean_value(label: str, value: object, language: str, script: str) -> str | None:
    """Return the cleaned value, or None if it cannot be repaired into a well-formed one."""
    text = normalize_text(str(value)).strip()
    if not text or "\n" in text:
        return None
    # A value matching an artifact pattern would trip the corpus-level artifact gate once filled into text.
    if has_artifacts(text, ARTIFACT_PATTERNS):
        return None
    letters = letters_for(script, language)

    if label == "GIVENNAME":
        return _clean_given_name(text, letters)
    if label == "SURNAME":
        return _clean_surname(text, letters)
    if label == "EMAIL":
        return text if EMAIL_RE.fullmatch(text) else None
    if label == "TELEPHONENUM":
        digits = sum(c.isdigit() for c in text)
        return (
            text
            if TELEPHONE_RE.fullmatch(text)
            and MIN_PHONE_DIGITS <= digits <= MAX_PHONE_DIGITS
            else None
        )
    if label == "ZIPCODE":
        return text if ZIPCODE_RE.fullmatch(text) else None
    if label == "BUILDINGNUM":
        return text if BUILDINGNUM_RE.fullmatch(text) else None
    if label == "CREDITCARDNUMBER":
        digits = sum(c.isdigit() for c in text)
        low, high = CREDITCARD_DIGIT_RANGE
        return text if CREDITCARD_RE.fullmatch(text) and low <= digits <= high else None
    if label in IDENTIFIER_LABELS:
        # Requiring two digits rejects word-like junk; every real identifier format in the pools has them.
        if IDENTIFIER_RE.fullmatch(text) and sum(c.isdigit() for c in text) >= 2:
            return text
        return None
    if label == "AGE":
        return (
            text if AGE_RE.fullmatch(text) and 0 < int(text) <= MAX_AGE_VALUE else None
        )
    if label == "CITY":
        return _clean_place(text, letters, allow_digits=False)
    if label == "STREET":
        return _clean_place(text, letters, allow_digits=True)
    return text


def expand_raw_value(label: str, value: object) -> list[str]:
    """Split one raw pool entry into candidate values (ZIPCODE entries are comma-joined lists)."""
    if label == "ZIPCODE":
        return [part for part in str(value).split(",") if part.strip()]
    return [str(value)]


@dataclass
class PoolReport:
    """Cleaning outcome per (script, language, label), for the corpus metadata."""

    sizes: dict[str, dict[str, dict[str, dict[str, int]]]] = field(default_factory=dict)
    dropped_labels: dict[str, dict[str, list[str]]] = field(default_factory=dict)

    def record(
        self, script: str, language: str, label: str, n_raw: int, n_clean: int
    ) -> None:
        self.sizes.setdefault(script, {}).setdefault(language, {})[label] = {
            "raw": n_raw,
            "clean": n_clean,
        }

    def drop(self, script: str, language: str, label: str) -> None:
        self.dropped_labels.setdefault(script, {}).setdefault(language, []).append(
            label
        )

    def as_dict(self) -> dict[str, object]:
        return {"pool_sizes": self.sizes, "dropped_labels": self.dropped_labels}


def min_pool_size(label: str) -> int:
    """Smallest cleaned pool a label needs to stay usable for a language."""
    if label in UNIQUE_LABELS:
        return MIN_UNIQUE_POOL_SIZE
    if label in FILLER_LABELS:
        return MIN_FILLER_POOL_SIZE
    return MIN_FILLER_POOL_SIZE


def clean_pools(
    raw_pools: Mapping[str, Mapping[str, Mapping[str, Sequence[object]]]],
) -> tuple[dict[str, dict[str, dict[str, tuple[str, ...]]]], PoolReport]:
    """Clean every kept label's pool, dropping labels whose cleaned pool is too small.

    Cleaned values are deduplicated and sorted, so downstream draws are deterministic regardless of source order.
    """
    report = PoolReport()
    cleaned: dict[str, dict[str, dict[str, tuple[str, ...]]]] = {}
    for script, languages in raw_pools.items():
        for language, label_pools in languages.items():
            for label, values in label_pools.items():
                if label not in POOL_LABELS_TO_KEEP:
                    continue
                kept = {
                    cleaned_value
                    for value in values
                    for candidate in expand_raw_value(label, value)
                    if (
                        cleaned_value := clean_value(label, candidate, language, script)
                    )
                    is not None
                }
                report.record(script, language, label, len(values), len(kept))
                if len(kept) < min_pool_size(label):
                    report.drop(script, language, label)
                    continue
                cleaned.setdefault(script, {}).setdefault(language, {})[label] = tuple(
                    sorted(kept)
                )
    return cleaned, report

