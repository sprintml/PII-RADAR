"""Stable 64-bit blake2b hashes that ignore `PYTHONHASHSEED`.

`derive_seed` NUL-terminates every part, `digest64` hashes the bare UTF-8; they are not
interchangeable, and on-disk gazetteer arrays and every synthetic-profile RNG stream depend on which one was used.
"""

from __future__ import annotations

import hashlib


def _blake2b64(data: bytes) -> int:
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "big")


def derive_seed(*parts: object) -> int:
    """A stable 64-bit seed from ordered parts; distinct part tuples give independent RNG streams."""
    return _blake2b64(b"".join(str(part).encode("utf-8") + b"\x00" for part in parts))


def digest64(text: str) -> int:
    """The 64-bit blake2b key of a string's UTF-8 bytes, with no separators."""
    return _blake2b64(text.encode("utf-8"))
