"""Obfuscated e-mail spellings and the file-stem suffixes that mark obfuscated story files."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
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


def obfuscate_records(
    records: Sequence[Mapping[str, str]], email_by_user_id: Mapping[str, str], at_token: str
) -> list[dict[str, str]]:
    """Copies of ``records`` with each email's @ rewritten as ``at_token`` in ``text``."""
    out: list[dict[str, str]] = []
    unmatched: list[str] = []
    for record in records:
        user_id = str(record["user_id"])
        email = email_by_user_id[user_id]
        if email not in record["text"]:
            unmatched.append(user_id)
            continue
        obfuscated = email.replace("@", at_token)
        out.append({**record, "text": record["text"].replace(email, obfuscated)})
    assert not unmatched, f"{len(unmatched)} records without their email (e.g. {unmatched[:5]})"
    return out
