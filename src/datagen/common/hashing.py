"""Stable 64-bit blake2b hashes that ignore `PYTHONHASHSEED`.

`derive_seed` NUL-terminates every part, `digest64` hashes the bare UTF-8; they are not
interchangeable, and on-disk gazetteer arrays and every synthetic-profile RNG stream depend on which one was used.
"""

from __future__ import annotations

import hashlib

_DIGEST_BYTES = 8


def derive_seed(*parts: object) -> int:
    """A stable 64-bit seed from ordered parts; distinct part tuples give independent RNG streams."""
    hasher = hashlib.blake2b(digest_size=_DIGEST_BYTES)
    for part in parts:
        hasher.update(str(part).encode("utf-8"))
        hasher.update(b"\x00")
    return int.from_bytes(hasher.digest(), "big")


def digest64(text: str) -> int:
    """The 64-bit blake2b key of a string's UTF-8 bytes, with no separators."""
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=_DIGEST_BYTES).digest(), "big")
