"""Schema-parameterized profile rendering and token annotation.

This is the single implementation of the ``plain-key-value-v1`` grammar and of
the character-span to token-role/field-id mapping that every profile cache is
built from.  It was factored out of :mod:`.reconstruction` so that caches over
different field vocabularies (Privasis' twenty fields, the 10.67M pool's
twenty-seven) share one renderer and cannot drift apart.

The rendered form is ``key: value; key: value``: field names verbatim, ``": "``
between a key and its value, ``"; "`` between fields, no prefix, suffix, or
special tokens.  Fields whose value is absent or empty are skipped entirely, so
a profile's rendered length depends on which fields it actually states.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from ..contracts import (
    PROFILE_NO_FIELD_ID,
    PROFILE_TOKEN_ROLE_KEY,
    PROFILE_TOKEN_ROLE_OTHER,
    PROFILE_TOKEN_ROLE_VALUE,
)


# (start, stop, role, field_id) over the rendered string's character indices.
CharacterSpan = tuple[int, int, int, int]


def profile_mapping(profile: str | Mapping[str, Any]) -> Mapping[str, Any]:
    """Coerce a JSON string or mapping into the profile's field mapping."""
    if isinstance(profile, str):
        try:
            payload = json.loads(profile)
        except json.JSONDecodeError as error:
            raise ValueError("profile is not valid JSON") from error
    elif isinstance(profile, Mapping):
        payload = profile
    else:
        raise ValueError("profile must be a JSON string or mapping")

    nested = payload.get("profile")
    if nested is not None:
        payload = nested
    if not isinstance(payload, Mapping):
        raise ValueError("profile payload must contain a profile mapping")
    return payload


def render_profile(
    profile: str | Mapping[str, Any],
    keys: Sequence[str],
) -> tuple[str, list[CharacterSpan]]:
    """Render the allowed fields in ``keys`` order and return their spans.

    A field's index in ``keys`` is its field id, so the caller's key order is
    what the cached ``profile_field_ids`` mean.
    """
    values = profile_mapping(profile)
    parts: list[str] = []
    spans: list[CharacterSpan] = []
    cursor = 0
    for field_id, key in enumerate(keys):
        value = values.get(key)
        if value is None or value == "":
            continue
        if isinstance(value, (Mapping, list, tuple, set)):
            raise ValueError(f"profile field {key!r} must be scalar")
        if parts:
            parts.append("; ")
            cursor += 2
        parts.append(key)
        spans.append((cursor, cursor + len(key), PROFILE_TOKEN_ROLE_KEY, field_id))
        cursor += len(key)
        parts.append(": ")
        cursor += 2
        rendered_value = str(value)
        parts.append(rendered_value)
        spans.append(
            (
                cursor,
                cursor + len(rendered_value),
                PROFILE_TOKEN_ROLE_VALUE,
                field_id,
            )
        )
        cursor += len(rendered_value)
    if not parts:
        raise ValueError("profile contains no non-empty allowed fields")
    return "".join(parts), spans


def annotate_offsets(
    offsets: Sequence[tuple[int, int]],
    spans: Sequence[CharacterSpan],
    *,
    source_index: int | str,
) -> tuple[list[int], list[int]]:
    """Map a fast tokenizer's offsets onto per-token roles and field ids.

    A token that overlaps two different fields is a hard error rather than an
    arbitrary tie-break: every per-field metric downstream is only meaningful
    while each token belongs to exactly one field.
    """
    roles: list[int] = []
    field_ids: list[int] = []
    for token_start, token_end in offsets:
        matches = {
            (role, field_id)
            for span_start, span_end, role, field_id in spans
            if max(int(token_start), span_start) < min(int(token_end), span_end)
        }
        if len(matches) > 1:
            raise ValueError(
                f"Profile at source row {source_index} has a token spanning "
                "multiple profile fields"
            )
        if matches:
            role, field_id = matches.pop()
        else:
            role, field_id = PROFILE_TOKEN_ROLE_OTHER, PROFILE_NO_FIELD_ID
        roles.append(role)
        field_ids.append(field_id)
    return roles, field_ids


__all__ = [
    "CharacterSpan",
    "annotate_offsets",
    "profile_mapping",
    "render_profile",
]
