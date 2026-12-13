"""Reference lookups for personal names, which measure realism rather than validity.

Each set on disk is a sorted `uint64` `.npy` array of `digest(fold(value))` keys, memory-mapped and
binary-searched; postal registries are `postal/<CC>.tsv.gz` keyed by `fold(postcode)`. When a file
is absent a lookup answers None.
"""

from __future__ import annotations

import gzip
import os
import re
from collections.abc import Iterable, Mapping
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..common.hashing import digest64
from ..common.paths import QUALITY_ROOT
from ..common.text import strip_marks

REFERENCE_DIR = Path(os.environ.get("PII_QUALITY_REFERENCE_DIR", QUALITY_ROOT / "reference"))
POSTAL_DIR = REFERENCE_DIR / "postal"

GIVEN_NAMES = "given_names"
FAMILY_NAMES = "family_names"

# `[\W_]` rather than `[^0-9a-z]`, which would fold every non-Latin value to the empty string.
_NON_ALNUM_RE = re.compile(r"[\W_]+", re.UNICODE)


def fold(text: str) -> str:
    """Casefolded, accent-stripped, single-spaced form: the key every reference file is stored under."""
    return " ".join(_NON_ALNUM_RE.sub(" ", strip_marks(text)).split())


def digest(text: str) -> np.uint64:
    """The 64-bit key stored in the `.npy` files for a folded string."""
    return np.uint64(digest64(text))


def build_set(values: Iterable[str]) -> np.ndarray:
    """Fold, hash, sort and deduplicate -- the array shape the loaders expect."""
    digests = {digest(folded) for folded in (fold(v) for v in values) if folded}
    return np.sort(np.fromiter(digests, dtype=np.uint64, count=len(digests)))


@lru_cache(maxsize=4)
def load_set(name: str) -> np.ndarray | None:
    """Memory-map one reference set, or None when it has not been fetched."""
    path = REFERENCE_DIR / f"{name}.npy"
    if not path.exists():
        return None
    return np.load(path, mmap_mode="r")


def contains(name: str, value: str) -> bool | None:
    """Whether `value` is in the named set. None means the set is unavailable, not that it missed."""
    table = load_set(name)
    if table is None or table.size == 0:
        return None
    folded = fold(value)
    if not folded:
        return False
    key = digest(folded)
    index = int(np.searchsorted(table, key))
    return index < table.size and bool(table[index] == key)


@lru_cache(maxsize=32)
def postal_places(region: str) -> Mapping[str, tuple[str, ...]] | None:
    """Folded postcode to the place names it covers, loaded and cached per country."""
    path = POSTAL_DIR / f"{region.upper()}.tsv.gz"
    if not path.exists():
        return None
    places_by_code: dict[str, tuple[str, ...]] = {}
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            code, _, joined = line.rstrip("\n").partition("\t")
            if code:
                places_by_code[code] = tuple(joined.split("|")) if joined else ()
    return places_by_code
