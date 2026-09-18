"""Turning a planned template and two profiles into one training pair.

A document is drawn a source profile and a target profile, and every slot the
plan left is rendered from both: the source's value is what the input document
says, the target's is what the model has to write in its place. The two are
rendered under one *style* -- one address shape per address, one decision each
about the state and the country, one date layout -- because a replacement is
decoded from the frames its own source span expands into, so a target laid out
differently from its source either does not fit or teaches a reshaping the
model cannot see. The postcode's form is the exception: it is fixed per
profile rather than per document, by
`profiles.synthesis.mix_profile_postcode_format`, because a postcode with
letters in is a different value and not another way of writing the same one.

Nothing here is an inference-time mechanism. The final model reads a document
and writes replacements itself, with no pool, no shape table and no date
inventory; these rules shape the training targets only.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..contracts import DERIVED_FIELDS
from ..formats import parse_date, value_origin
from ..natural import Replacement
from ..profiles.pool import ProfilePool, street_line
from .addresses import (
    ADDRESS_SHAPE_INDEX,
    COUNTRY_SHORTEN_SHARE,
    STATE_SHORTEN_SHARE,
    address_groups,
    address_part,
    address_shapes,
    compose_address,
    country_value,
    has_short_country,
    has_short_state,
    state_value,
)
from .dates import draw_date_format, render_date
from .planning import Slot, required_fields


@dataclass(frozen=True)
class DocumentStyle:
    """Everything one document decided before its values were written.

    Drawn from a stream of its own, so how a document lays its addresses and
    dates out cannot shift which profiles it is paired with.
    """

    language: str | None
    shapes: tuple[str | None, ...]
    shorten_state: bool
    shorten_country: bool
    date_index: int
    date_layout: str


@dataclass(frozen=True)
class PreparedDocument:
    """One document's profiles and the replacements they render, ready to tokenize."""

    text: str
    slots: tuple[Slot, ...]
    replacements: tuple[Replacement, ...]
    source_identity: str
    target_identity: str
    target_profile: Mapping[str, Any]
    style: DocumentStyle
    counts: Counter


def _recase(value: str, like: str) -> str:
    if like.isupper():
        return value.upper()
    if like[:1].isupper():
        return value[:1].upper() + value[1:]
    return value


def birth_date(profile: Mapping[str, Any], identity: str, style: DocumentStyle) -> str | None:
    """The profile's date of birth in the document's layout, or ``None``.

    ``None`` means the pool's own rendering could not be read as a date, which
    is the caller's signal to leave both sides of the pair verbatim rather than
    reformat one of them.
    """
    value = str(profile.get("date_of_birth") or "")
    parsed = parse_date(value, value_origin(identity, profile))
    if parsed is None:
        return None
    day, month, year = parsed
    return render_date(day, month, year, style.date_layout, language=style.language)


def slot_value(profile: Mapping[str, Any], slot: Slot, shape: str | None = None, *,
               shorten_state: bool = False, shorten_country: bool = False,
               date: str | None = None) -> str:
    """Render the profile's value for one slot, matching the template's surface form.

    ``shape`` is the layout a composed address is written in and is required
    for one. ``date`` is the already-rendered birth date, so both profiles of a
    pair are written in the document's one drawn layout or neither is.
    """
    if slot.pii_type == "name":
        return f"{profile['given_name']} {profile['last_name']}"
    if slot.pii_type == "full_address":
        if shape is None:
            raise ValueError("A full_address slot needs a shape from `address_shape`")
        return compose_address(profile, shape, shorten_state=shorten_state,
                               shorten_country=shorten_country)
    if slot.pii_type == "state":
        return state_value(profile, shorten=shorten_state)
    if slot.pii_type == "country":
        return country_value(profile, shorten=shorten_country)
    if slot.pii_type == "date_of_birth":
        return date if date is not None else str(profile["date_of_birth"])
    if slot.pii_type in DERIVED_FIELDS:
        # The 17% of `<ADDRESS_STREET>` annotations whose original already
        # carried the number keep the shape their author gave them; the rest
        # are the bare street the upstream corpora annotate four times in five.
        if slot.pii_type == "street" and any(char.isdigit() for char in slot.original):
            return street_line(profile)
        return address_part(profile, slot.pii_type)
    value = str(profile[slot.pii_type])
    if slot.pii_type == "sex":
        if len(slot.original) == 1:
            # OpenPII writes `M` / `F` / `O`; pool values are words.
            letter = {"male": "M", "female": "F"}.get(value.lower(), "O")
            return letter if slot.original.isupper() else letter.lower()
        return _recase(value, slot.original)
    return value


def draw_style(rng: random.Random, slots: Sequence[Slot], *, language: str | None,
               source: Mapping[str, Any], target: Mapping[str, Any]) -> DocumentStyle:
    """Draw one document's address shapes, state and country forms and date layout.

    The state is shortened only when *both* profiles have a short form. A
    document that wrote `BA` for a Brazilian source and `Oslo` for a Norwegian
    target would be asking the model to expand a code it was never shown the
    rule for, so the draw is resolved against the pair rather than against the
    document alone. The country follows the same rule and is drawn from the
    same stream, one draw after it, so the two move independently.
    """
    shapes = tuple(address_shapes(rng, slots, source, target))
    shorten_state = (rng.random() < STATE_SHORTEN_SHARE
                     and has_short_state(source) and has_short_state(target))
    shorten_country = (rng.random() < COUNTRY_SHORTEN_SHARE
                       and has_short_country(source) and has_short_country(target))
    date_index, date_layout = draw_date_format(rng, language)
    return DocumentStyle(language, shapes, shorten_state, shorten_country,
                         date_index, date_layout)


def style_counts(slots: Sequence[Slot], style: DocumentStyle) -> Counter:
    """What one document's style actually produced, for the manifest."""
    counts: Counter = Counter()
    groups = address_groups(slots)
    counts["address_slots"] += sum(group is not None for group in groups)
    counts["address_values"] += len({group for group in groups if group is not None})
    for shape in style.shapes:
        # The weights are nominal: a shape naming a field either profile leaves
        # unstated is never drawn, so only the build knows the mix.
        if shape is not None:
            counts[f"address_shape_{ADDRESS_SHAPE_INDEX[shape]}"] += 1
    # A layout is drawn for every document but only spent by one that states a
    # birth date, so only those are tallied: otherwise the inventory's mix
    # would read as uniform whatever the documents did with it.
    if any(slot.pii_type == "date_of_birth" for slot in slots):
        counts["date_slots"] += 1
        counts[f"date_format_{style.date_index}"] += 1
    for field, drawn in (("state", style.shorten_state),
                         ("country", style.shorten_country)):
        written = sum(slot.pii_type == field for slot in slots)
        written += sum(shape is not None and f"{{{field}}}" in shape
                       for shape in style.shapes)
        counts[f"{field}_slots"] += written
        if drawn:
            counts[f"{field}_shortened"] += written
    # The postcode's form is the profile's, not the document's, so it is tallied
    # where the profile is: `prepare_document`.
    counts["postcode_slots"] += (
        sum(slot.pii_type == "postcode" for slot in slots)
        + sum(shape is not None and "{postcode}" in shape for shape in style.shapes)
    )
    return counts


def prepare_document(text: str, slots: Sequence[Slot], *, pool: ProfilePool,
                     rng: random.Random, style_rng: random.Random, split: str,
                     language: str | None) -> tuple[PreparedDocument | None, Counter]:
    """Draw one source and one target profile and render every slot from both."""
    required = sorted({field for slot in slots for field in required_fields(slot.pii_type)})
    try:
        source_identity, source = pool.sample(rng, split, required)
        target_identity, target = pool.sample(rng, split, required, exclude=source_identity)
    except RuntimeError:
        return None, Counter({"skipped_no_profile_with_required_fields": 1})

    style = draw_style(style_rng, slots, language=language, source=source, target=target)
    counts = style_counts(slots, style)
    source_date = target_date = None
    if any(slot.pii_type == "date_of_birth" for slot in slots):
        source_date = birth_date(source, source_identity, style)
        target_date = birth_date(target, target_identity, style)
        if source_date is None or target_date is None:
            # One side unreadable means the pair would be written in two
            # different layouts, so neither is reformatted and the document
            # keeps the pool's own renderings on both sides.
            counts["date_format_fallback"] += 1
            source_date = target_date = None

    replacements = tuple(
        Replacement(
            slot.start, slot.end, slot.pii_type,
            slot_value(source, slot, shape, shorten_state=style.shorten_state,
                       shorten_country=style.shorten_country, date=source_date),
            slot_value(target, slot, shape, shorten_state=style.shorten_state,
                       shorten_country=style.shorten_country, date=target_date),
        )
        for slot, shape in zip(slots, style.shapes, strict=True)
    )
    if counts["postcode_slots"] and any(
        character.isalpha() for character in str(source.get("postcode") or "")
    ):
        counts["postcode_alphanumeric"] += counts["postcode_slots"]
    counts[f"source_profiles_{source_identity.split(':', 1)[0]}"] += 1
    counts[f"target_profiles_{target_identity.split(':', 1)[0]}"] += 1
    return PreparedDocument(
        text, tuple(slots), replacements, source_identity, target_identity,
        target, style, counts,
    ), Counter()


__all__ = [
    "DocumentStyle",
    "PreparedDocument",
    "birth_date",
    "draw_style",
    "prepare_document",
    "slot_value",
    "style_counts",
]
