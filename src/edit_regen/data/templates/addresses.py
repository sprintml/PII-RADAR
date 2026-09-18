"""How a profile's address reaches a document, and in how many shapes.

The pool states one ``address`` per profile -- the whole thing, ``street,
number, postcode, city, country`` for one subset and ``number street`` for the
other -- plus ``city``, ``state``, ``postcode`` and ``country`` as fields of
their own. A document asks for something narrower and never the same thing
twice: a bare street, a building number, a street with its city, a four-part
postal block. So the profile is left alone and the *template* chooses, drawing
one of :data:`ADDRESS_SHAPES` per annotated address and composing it from the
parts.

Two things are drawn rather than fixed, both once per document:

* the shape, which decides which parts appear and in what order. The first
  cache rendered every one of its 1.2M ADDRESS edits as ``street, postcode,
  city, country``, so the model only ever saw an address written one way and
  scored 0.025 on an AI4Privacy benchmark whose addresses are mostly a bare
  street;
* whether the state is written short. The pool always states it long
  (``New South Wales``, ``Bayern``) and the English benchmarks almost always
  write it short (``NSW``, ``BY``), and nothing but a lookup connects the two
  (:mod:`~.subdivisions`).

Both are handed to *both* renderings of a slot: a source and a target address
differ in their values, never in their layout.
"""

from __future__ import annotations

import random
import re
from collections.abc import Mapping, Sequence
from string import Formatter
from typing import Any

from ..contracts import DERIVED_FIELDS, source_fields
from ..profiles.pool import split_address, street_line
from .planning import Slot
from .subdivisions import short_subdivision

# How a composed address is laid out, and how often. A shape is drawn per
# address (`address_shapes`), weighted towards the bare street the benchmarks
# carry.
#
# A shape naming a field either profile leaves unstated is not drawn (the
# mockaroo half of the pool states `state` for 16% of its rows and `postcode`
# for 23%), so no address is rendered with an empty part. `{street_line}` names
# only a field every composed slot already requires, so a shape can always be
# drawn.
#
# The seven original layouts are written over `{street_line}` -- the street and
# its building number joined the way the row's region writes them -- rather
# than over the raw `address`, which said `Lübsstraße, 115` whatever the
# locale. Four more came with the part split: a bare `{street}`, the two orders
# of a street and a number written apart, and a two-line European form. The
# original weights are renormalised by the 1.25 the four add.
ADDRESS_SHAPES: tuple[tuple[str, float], ...] = (
    ("{street_line}", 0.24),
    ("{street_line}, {city}", 0.12),
    ("{street_line}, {city}, {postcode}", 0.08),
    ("{street_line}, {postcode} {city}", 0.08),
    ("{street_line}, {city}, {state} {postcode}", 0.08),
    ("{street_line}\n{city}, {state} {postcode}\n{country}", 0.04),
    ("{street_line}, {postcode}, {city}, {country}", 0.16),
    ("{street}", 0.08),
    ("{street} {building_number}", 0.04),
    ("{building_number}, {street}", 0.04),
    ("{street_line}\n{postcode} {city}", 0.04),
)
ADDRESS_SHAPE_FIELDS: dict[str, tuple[str, ...]] = {
    shape: tuple(field for _, field, _, _ in Formatter().parse(shape) if field)
    for shape, _ in ADDRESS_SHAPES
}
# What a shape asks a profile to state. `street_line`, `street` and
# `building_number` are cut out of `address` at render time, so a shape naming
# them requires nothing that the bare `address` did not.
ADDRESS_SHAPE_SOURCE_FIELDS: dict[str, tuple[str, ...]] = {
    shape: tuple(dict.fromkeys(source for field in fields
                               for source in source_fields(field)))
    for shape, fields in ADDRESS_SHAPE_FIELDS.items()
}
ADDRESS_SHAPE_INDEX: dict[str, int] = {
    shape: index for index, (shape, _) in enumerate(ADDRESS_SHAPES)
}
# Punctuation, case and whitespace are not what tells two annotated addresses
# apart, so they are flattened before one value is looked for inside another.
# Letters of any script survive: an English Privasis record quite often carries
# its address in the subject's own alphabet.
ADDRESS_VALUE_NOISE = re.compile(r"\W+")
# How often a document writes the state short where a short form exists. Below
# a half so a model still sees the long name it is conditioned on more often
# than not, and high enough that the short form is not a rarity: the English
# benchmarks are 96% short, the pool is 100% long, and neither extreme is what
# a document in the wild looks like.
STATE_SHORTEN_SHARE = 0.4


def address_shape(rng: random.Random, *profiles: Mapping[str, Any]) -> str:
    """Draw one :data:`ADDRESS_SHAPES` layout every given profile can fill.

    Every profile has to state the shape's fields, because the caller renders
    the source and the target address with the one shape it gets back.
    """
    eligible = [
        (shape, weight)
        for shape, weight in ADDRESS_SHAPES
        if all(
            profile.get(field) not in (None, "")
            for field in ADDRESS_SHAPE_SOURCE_FIELDS[shape]
            for profile in profiles
        )
    ]
    if not eligible:
        raise ValueError("No address shape fits the profiles; none states `address`")
    return rng.choices([shape for shape, _ in eligible],
                       weights=[weight for _, weight in eligible])[0]


def address_groups(slots: Sequence[Slot]) -> list[int | None]:
    """Group the ``full_address`` slots that annotate one address; ``None`` elsewhere.

    Two annotations are the same address when their values normalize equal, or
    when one contains the other: Privasis annotates a record's address in
    several surface variants (`12 High St` and `12 High St, Apt 4, Leeds LS1
    1AA` both marked ADDRESS, often back to back), and each would otherwise
    draw its own layout. Every ``full_address`` slot in a document renders the
    same profile's address anyway, so the grouping decides layout, never
    content. The group is the index of its first slot.
    """
    indices = [index for index, slot in enumerate(slots)
               if slot.pii_type == "full_address"]
    keys = {index: f" {ADDRESS_VALUE_NOISE.sub(' ', slots[index].original.casefold()).strip()} "
            for index in indices}
    parent = {index: index for index in indices}

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for position, index in enumerate(indices):
        for other in indices[position + 1:]:
            one, two = keys[index], keys[other]
            if one.strip() and two.strip() and (one in two or two in one):
                parent[find(other)] = find(index)
    return [find(index) if index in parent else None for index in range(len(slots))]


def address_shapes(rng: random.Random, slots: Sequence[Slot],
                   *profiles: Mapping[str, Any]) -> list[str | None]:
    """One shape per annotated address per document, ``None`` for every other slot.

    A shape is handed to both renderings of a slot. A source written as a bare
    street and a target as four comma-separated parts would not fit the
    frame-expanded source span the CTC target decodes from, and the document
    would be dropped (skipped.replacement_too_long) -- or, worse where it did
    fit, teach the editor to reshape an address it cannot see the shape of.

    It is drawn once per address rather than once per slot
    (:func:`address_groups`), so a record that annotates one address four times
    over does not render it in four different layouts in a row.
    """
    shapes: list[str | None] = [None] * len(slots)
    drawn: dict[int, str] = {}
    for index, group in enumerate(address_groups(slots)):
        if group is None:
            continue
        if group not in drawn:
            drawn[group] = address_shape(rng, *profiles)
        shapes[index] = drawn[group]
    return shapes


def address_part(profile: Mapping[str, Any], field: str) -> str:
    """One derived half of a profile's address, or the two of them joined."""
    if field == "street_line":
        return street_line(profile)
    building_number, street = split_address(profile)
    return building_number if field == "building_number" else street


def state_value(profile: Mapping[str, Any], *, shorten: bool) -> str:
    """The profile's state as the document writes it: short where it can be.

    ``shorten`` is the document's own draw, and ``values.draw_style`` only sets
    it where *both* profiles of the pair have a short form, so the two sides are
    always written the same way. A state with no short form is written long
    whatever the draw said, which is what makes that check necessary.
    """
    name = str(profile.get("state") or "")
    if not shorten or not name:
        return name
    return short_subdivision(profile.get("region") or "", name) or name


def has_short_state(profile: Mapping[str, Any]) -> bool:
    """Whether this profile's state has a short form at all."""
    name = str(profile.get("state") or "")
    return bool(name) and short_subdivision(profile.get("region") or "", name) is not None


def compose_address(profile: Mapping[str, Any], shape: str, *,
                    shorten_state: bool = False) -> str:
    """Write one profile's address in ``shape``, cutting the parts it names."""
    return shape.format_map({
        field: (address_part(profile, field) if field in DERIVED_FIELDS
                else state_value(profile, shorten=shorten_state) if field == "state"
                else str(profile[field]))
        for field in ADDRESS_SHAPE_FIELDS[shape]
    })


__all__ = [
    "ADDRESS_SHAPES",
    "ADDRESS_SHAPE_FIELDS",
    "ADDRESS_SHAPE_INDEX",
    "ADDRESS_SHAPE_SOURCE_FIELDS",
    "ADDRESS_VALUE_NOISE",
    "STATE_SHORTEN_SHARE",
    "address_groups",
    "address_part",
    "address_shape",
    "address_shapes",
    "compose_address",
    "has_short_state",
    "state_value",
]
