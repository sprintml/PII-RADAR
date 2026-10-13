"""Schema-parameterized profile rendering and token annotation.

This is the single implementation of the ``plain-key-value-*`` grammars and of
the character-span to token-role/field-id mapping that every profile cache is
built from.  It was factored out of :mod:`.reconstruction` so that caches over
different field vocabularies (Privasis' twenty fields, the 10.67M pool's
twenty-seven) share one renderer and cannot drift apart.

The rendered form is ``key<pair>value<field>key<pair>value``: field names
verbatim, no prefix, suffix, or special tokens.  The two delimiters come from
the schema's :class:`ProfileGrammar` -- ``": "``/``"; "`` for
``plain-key-value-v1``, ``":"``/``";"`` for the compact
``plain-key-value-v2`` -- and are never written literally here.  Fields whose
value is absent or empty are skipped entirely, so a profile's rendered length
depends on which fields it actually states.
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
    ProfileGrammar,
    grammar_for_keys,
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
    *,
    grammar: ProfileGrammar | None = None,
) -> tuple[str, list[CharacterSpan]]:
    """Render the allowed fields in ``keys`` order and return their spans.

    A field's index in ``keys`` is its field id, so the caller's key order is
    what the cached ``profile_field_ids`` mean.  The delimiters default to the
    grammar of the schema that owns ``keys``, so a caller that already states
    its vocabulary cannot pair it with the wrong grammar by omission.
    """
    if grammar is None:
        grammar = grammar_for_keys(keys)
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
        if grammar.field in str(value):
            # The field separator is the only sequence the parser splits on, so
            # a value containing it would render text that cannot be split back
            # into the fields it came from.
            raise ValueError(
                f"profile field {key!r} contains the {grammar.name} field "
                f"separator {grammar.field!r}: {value!r}"
            )
        if parts:
            parts.append(grammar.field)
            cursor += len(grammar.field)
        parts.append(key)
        spans.append((cursor, cursor + len(key), PROFILE_TOKEN_ROLE_KEY, field_id))
        cursor += len(key)
        parts.append(grammar.pair)
        cursor += len(grammar.pair)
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


def qwen_profile_ids(profile: Mapping[str, Any], qwen, keys: Sequence[str], *,
                     grammar: ProfileGrammar | None = None) -> list[int]:
    """Qwen ids of ``profile`` rendered over ``keys`` in that order, closed by EOS.

    Built exactly as the 10M pool cache builds its ``input_ids``, so a pool row
    can stand in for a text-conditioned document's profile prefix when a
    benchmark is conditioned at evaluation. The single trailing EOS is the
    invariant the model splits a row on: ``document_mask`` cuts at the row's
    *first* EOS, so nothing may write one earlier.
    """
    return qwen_profiles_ids([profile], qwen, keys, grammar=grammar)


# What separates the profiles of a several-profile prefix. One token and no
# special id, so the row's first EOS still closes the whole prefix.
PROFILE_PREFIX_SEPARATOR = "\n"


def qwen_profiles_ids(profiles: Sequence[Mapping[str, Any]], qwen, keys: Sequence[str], *,
                      grammar: ProfileGrammar | None = None) -> list[int]:
    """Qwen ids of every profile, one per line in the given order, closed by one EOS.

    The k-th line is the profile the document's k-th person is rewritten
    towards. The text is tokenized once, so a prefix built here at evaluation
    is the prefix the build wrote. A profile whose rendering holds a newline
    would read as two lines, so it is refused.
    """
    if qwen.eos_token_id is None:
        raise RuntimeError("The Qwen tokenizer must define an EOS token")
    if not profiles:
        raise ValueError("a profile prefix needs at least one profile")
    texts = [render_profile(profile, keys, grammar=grammar)[0] for profile in profiles]
    if len(texts) > 1 and any(PROFILE_PREFIX_SEPARATOR in text for text in texts):
        raise ValueError("a rendered profile holds the profile separator (a newline)")
    text = PROFILE_PREFIX_SEPARATOR.join(texts)
    ids = [int(value) for value in qwen(text, add_special_tokens=False)["input_ids"]]
    return [*ids, int(qwen.eos_token_id)]


__all__ = [
    "PROFILE_PREFIX_SEPARATOR",
    "CharacterSpan",
    "annotate_offsets",
    "profile_mapping",
    "qwen_profile_ids",
    "qwen_profiles_ids",
    "render_profile",
]
