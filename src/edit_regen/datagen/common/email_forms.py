"""Obfuscated e-mail spellings and the file-stem suffixes that mark obfuscated story files."""

from __future__ import annotations

from types import MappingProxyType

AT_TOKEN_BY_STYLE = MappingProxyType({"at": "[at]", "at_spaced": " [at] "})
# Longest suffix first so `_at_spaced` is not consumed as `_at`.
EMAIL_VARIANT_SUFFIXES = ("_at_spaced", "_at")
# Every at-sign spelling a renderer may emit and the validator must recover.
OBFUSCATED_AT_TOKENS = (*AT_TOKEN_BY_STYLE.values(), "(at)")


def email_variants(email: str) -> tuple[str, ...]:
    """The plain-@ form first, then the `[at]` forms; consumers wanting one canonical value take the first."""
    email = email.strip()
    if "@" not in email:
        return (email,) if email else ()
    return (email, *(email.replace("@", token) for token in AT_TOKEN_BY_STYLE.values()))


def strip_email_variant_suffix(split: str) -> str:
    """The base split name of a possibly email-obfuscated file stem (`stories_at` -> `stories`)."""
    for suffix in EMAIL_VARIANT_SUFFIXES:
        if split.endswith(suffix):
            return split[: -len(suffix)]
    return split

