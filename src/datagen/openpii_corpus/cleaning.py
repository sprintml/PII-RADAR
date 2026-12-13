"""Cleaning of OpenPII attribute values: repair what can be repaired, reject what cannot be filled into text."""

import re
from collections.abc import Mapping, Sequence

from ..common.labels import ARTIFACT_PATTERNS, NAME_LABELS, TARGET_LABELS, UNIQUE_LABELS
from ..common.value_patterns import (
    AGE_RE, BUILDINGNUM_RE, CREDITCARD_DIGIT_RANGE, CREDITCARD_RE, EMAIL_RE, IDENTIFIER_RE, MAX_AGE_VALUE,
    MAX_PHONE_DIGITS, MIN_PHONE_DIGITS, TELEPHONE_RE, ZIPCODE_RE, has_artifacts, letters_for, normalize_text,
)

IDENTIFIER_LABELS = frozenset({"SOCIALNUM", "PASSPORTNUM", "DRIVERLICENSENUM", "IDCARDNUM", "TAXNUM"})
PATTERN_BY_LABEL = {"EMAIL": EMAIL_RE, "ZIPCODE": ZIPCODE_RE, "BUILDINGNUM": BUILDINGNUM_RE}
MAX_PLACE_LENGTH = 60

# DATE is excluded: birthdates are always derived from AGE, so a DATE pool would never be drawn from.
POOL_LABELS_TO_KEEP = frozenset({*NAME_LABELS, *(label for label in TARGET_LABELS if label != "DATE")})
# A smaller unique pool cannot issue distinct values per persona; a smaller pool of any other label is
# near-constant, since shared values across personas are acceptable there and only diversity matters.
MIN_UNIQUE_POOL_SIZE = 1000
MIN_FILLER_POOL_SIZE = 20


def clean_value(label: str, value: object, language: str, script: str) -> str | None:
    """Return the cleaned value, or None if it cannot be repaired into a well-formed one."""
    text = normalize_text(str(value)).strip()
    # A value matching an artifact pattern would trip the corpus-level artifact gate once filled into text.
    if not text or "\n" in text or has_artifacts(text, ARTIFACT_PATTERNS):
        return None
    letters = letters_for(script, language)
    digits = sum(char.isdigit() for char in text)
    name_token = rf"[{letters}][{letters}'\-]*"
    if label == "GIVENNAME":
        valid = re.fullmatch(name_token, text)
    elif label == "SURNAME":
        valid = re.fullmatch(rf"{name_token}(?: {name_token})?", text)
    elif label == "TELEPHONENUM":
        valid = TELEPHONE_RE.fullmatch(text) and MIN_PHONE_DIGITS <= digits <= MAX_PHONE_DIGITS
    elif label == "CREDITCARDNUMBER":
        valid = CREDITCARD_RE.fullmatch(text) and CREDITCARD_DIGIT_RANGE[0] <= digits <= CREDITCARD_DIGIT_RANGE[1]
    elif label in IDENTIFIER_LABELS:
        # Requiring two digits rejects word-like junk; every real identifier format in the pools has them.
        valid = IDENTIFIER_RE.fullmatch(text) and digits >= 2
    elif label == "AGE":
        valid = AGE_RE.fullmatch(text) and 0 < int(text) <= MAX_AGE_VALUE
    elif label in ("CITY", "STREET"):
        text = re.sub(r"\s+", " ", text)
        allowed = letters + ("0-9" if label == "STREET" else "")
        valid = re.fullmatch(rf"[{allowed}][{allowed} .'\-]*", text) and 2 <= len(text) <= MAX_PLACE_LENGTH
    else:
        valid = label not in PATTERN_BY_LABEL or PATTERN_BY_LABEL[label].fullmatch(text)
    return text if valid else None


def clean_pools(
    raw_pools: Mapping[str, Mapping[str, Mapping[str, Sequence[object]]]],
) -> dict[str, dict[str, dict[str, tuple[str, ...]]]]:
    """Clean every kept label's `script -> language -> label` pool, dropping labels whose cleaned pool is too small.

    Cleaned values are deduplicated and sorted, so downstream draws are deterministic regardless of source order.
    """
    pools: dict[str, dict[str, dict[str, tuple[str, ...]]]] = {}
    for script, languages in raw_pools.items():
        for language, label_pools in languages.items():
            for label, values in label_pools.items():
                if label not in POOL_LABELS_TO_KEEP:
                    continue
                split = label == "ZIPCODE"  # ZIPCODE entries are comma-joined lists.
                parts = (part for value in values for part in (str(value).split(",") if split else [str(value)]))
                cleaned = (clean_value(label, part, language, script) for part in parts)
                kept = {value for value in cleaned if value is not None}
                if len(kept) >= (MIN_UNIQUE_POOL_SIZE if label in UNIQUE_LABELS else MIN_FILLER_POOL_SIZE):
                    pools.setdefault(script, {}).setdefault(language, {})[label] = tuple(sorted(kept))
    return pools
