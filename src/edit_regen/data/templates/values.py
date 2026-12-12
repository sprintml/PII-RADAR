"""Turning a planned template and its profiles into one training pair.

A document is drawn a source profile and a target profile per person -- one
pair for the one-person documents of the default build, one per order person
for the multiperson rows -- and every slot the plan left is rendered from its
person's pair: the source's value is what the input document says, the
target's is what the model has to write in its place. The two are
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
from ..profiles.address_parts import street_line
from ..profiles.pool import ProfilePool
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
    dates out cannot shift which profiles it is paired with. The state and the
    country are decided once per document and resolved per profile pair, so
    ``shorten_state`` and ``shorten_country`` hold one flag per prefix profile.
    """

    language: str | None
    shapes: tuple[str | None, ...]
    shorten_state: tuple[bool, ...]
    shorten_country: tuple[bool, ...]
    date_index: int
    date_layout: str


@dataclass(frozen=True)
class PreparedDocument:
    """One document's profiles and the replacements they render, ready to tokenize.

    ``target_profiles`` is the prefix in order: profile k is what person k --
    and person k + n, k + 2n, ... past the prefix's n profiles -- is rewritten
    towards, and a position no person reaches holds a distractor.
    ``source_identities`` names the source profiles of the persons that do
    render a slot, in the same order.
    """

    text: str
    slots: tuple[Slot, ...]
    replacements: tuple[Replacement, ...]
    source_identities: tuple[str, ...]
    target_identities: tuple[str, ...]
    target_profiles: tuple[Mapping[str, Any], ...]
    style: DocumentStyle
    counts: Counter


def profile_index(slot: Slot, prefix_profiles: int) -> int:
    """The prefix profile a slot renders: person k takes profile (k - 1) mod n."""
    return (slot.persona - 1) % prefix_profiles


# What two persons of one document may not share, by slot type: a name is its
# two halves, a whole address its street line, anything else the value it
# renders. Two persons with one city would write two different source cities
# as one target city, which is the a -> b' mapping the persons exist to rule out.
DISTINCT_KEYS: dict[str, tuple[str, ...]] = {
    "name": ("given_name", "last_name"),
    "full_address": ("address",),
}


def distinct_keys(pii_type: str) -> tuple[str, ...]:
    """The values a slot type compares across persons."""
    return DISTINCT_KEYS.get(pii_type, (pii_type,))


def distinct_value(profile: Mapping[str, Any], key: str) -> str:
    """One of those values, case-folded; a derived key is cut out of the address."""
    value = address_part(profile, key) if key in DERIVED_FIELDS else profile.get(key)
    return " ".join(str(value or "").split()).casefold()


class _Unshared:
    """``ProfilePool.sample``'s ``match``: no value another person already holds."""

    description = "values no other person of the document holds"

    def __init__(self, keys: Sequence[str], taken: Mapping[str, set[str]]):
        self.keys, self.taken = tuple(keys), taken

    def __call__(self, row: Mapping[str, Any]) -> bool:
        return all(distinct_value(row, key) not in self.taken[key] for key in self.keys)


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
               pairs: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]] | None],
               prefix_profiles: int = 1) -> DocumentStyle:
    """Draw one document's address shapes, state and country forms and date layout.

    ``pairs`` holds each prefix profile's (source, target) pair, ``None`` where
    no person renders a slot. A shape is drawn from those its slot's pair can
    both fill.

    The state is shortened only where *both* profiles of a pair have a short
    form. A document that wrote `BA` for a Brazilian source and `Oslo` for a
    Norwegian target would be asking the model to expand a code it was never
    shown the rule for, so the document's one draw is resolved against each
    pair rather than against the document alone. The country follows the same
    rule and is drawn from the same stream, one draw after it, so the two move
    independently.
    """
    def pair_of(slot: Slot):
        return pairs[profile_index(slot, prefix_profiles)]

    shapes = tuple(address_shapes(rng, slots, profiles_of=pair_of))
    state_drawn = rng.random() < STATE_SHORTEN_SHARE
    country_drawn = rng.random() < COUNTRY_SHORTEN_SHARE
    shorten_state = tuple(
        state_drawn and pair is not None and all(has_short_state(side) for side in pair)
        for pair in pairs)
    shorten_country = tuple(
        country_drawn and pair is not None and all(has_short_country(side) for side in pair)
        for pair in pairs)
    date_index, date_layout = draw_date_format(rng, language)
    return DocumentStyle(language, shapes, shorten_state, shorten_country,
                         date_index, date_layout)


def _carries(slot: Slot, shape: str | None, field: str) -> int:
    """Whether a slot writes ``field``, as itself or as part of its address shape."""
    return int(slot.pii_type == field) + int(shape is not None and f"{{{field}}}" in shape)


def style_counts(slots: Sequence[Slot], style: DocumentStyle, *,
                 prefix_profiles: int = 1) -> Counter:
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
    # A layout is drawn for every document but only spent by a pair that states
    # a birth date, so only those are tallied: otherwise the inventory's mix
    # would read as uniform whatever the documents did with it.
    dated = len({profile_index(slot, prefix_profiles) for slot in slots
                 if slot.pii_type == "date_of_birth"})
    counts["date_slots"] += dated
    if dated:
        counts[f"date_format_{style.date_index}"] += dated
    for field, drawn in (("state", style.shorten_state),
                         ("country", style.shorten_country)):
        for slot, shape in zip(slots, style.shapes, strict=True):
            written = _carries(slot, shape, field)
            counts[f"{field}_slots"] += written
            if drawn[profile_index(slot, prefix_profiles)]:
                counts[f"{field}_shortened"] += written
    # The postcode's form is the profile's, not the document's, so it is tallied
    # where the profile is: `prepare_document`.
    counts["postcode_slots"] += sum(_carries(slot, shape, "postcode")
                                    for slot, shape in zip(slots, style.shapes, strict=True))
    return counts


def persons_label(persons: int) -> str:
    """How a document's person count is tallied: 1-4 apiece, then together."""
    return str(persons) if persons < 5 else "5plus"


def prepare_document(text: str, slots: Sequence[Slot], *, pool: ProfilePool,
                     rng: random.Random, style_rng: random.Random, split: str,
                     language: str | None,
                     prefix_profiles: int = 1) -> tuple[PreparedDocument | None, Counter]:
    """Draw a source and a target profile per person and render every slot from its pair.

    A one-person document draws one pair, as it always has. Persons past the
    prefix's ``prefix_profiles`` wrap: person k renders pair (k - 1) mod n, so
    persons 1 and 5 share a source and a target. Every identity is distinct,
    and two persons whose slots render the same kind of value draw profiles
    that differ in it on both sides (:data:`DISTINCT_KEYS`). A prefix position
    no person reaches is filled with a distractor target, so the prefix always
    holds ``prefix_profiles`` profiles, the persons' in order first.
    """
    by_index: dict[int, list[Slot]] = {}
    for slot in slots:
        by_index.setdefault(profile_index(slot, prefix_profiles), []).append(slot)
    persons = max((slot.persona for slot in slots), default=1)
    try:
        pairs, identities = _draw_pairs(pool, rng, split, by_index, prefix_profiles)
        distractors = _draw_distractors(pool, rng, split, pairs, identities)
    except RuntimeError:
        counts = Counter({"skipped_no_profile_with_required_fields": 1})
        if prefix_profiles > 1:
            counts[f"skipped_no_profile_with_required_fields_persons_{persons_label(persons)}"] += 1
        return None, counts

    style = draw_style(style_rng, slots, language=language, pairs=pairs,
                       prefix_profiles=prefix_profiles)
    counts = style_counts(slots, style, prefix_profiles=prefix_profiles)
    dates = _birth_dates(by_index, pairs, identities, style, counts)
    replacements = []
    for slot, shape in zip(slots, style.shapes, strict=True):
        index = profile_index(slot, prefix_profiles)
        source_date, target_date = dates.get(index, (None, None))
        rendered = (
            slot_value(side, slot, shape, shorten_state=style.shorten_state[index],
                       shorten_country=style.shorten_country[index], date=date)
            for side, date in zip(pairs[index], (source_date, target_date), strict=True)
        )
        replacements.append(Replacement(slot.start, slot.end, slot.pii_type, *rendered))
    for index, members in sorted(by_index.items()):
        source, target = pairs[index]
        written = sum(_carries(slot, shape, "postcode")
                      for slot, shape in zip(slots, style.shapes, strict=True)
                      if profile_index(slot, prefix_profiles) == index)
        if written and any(character.isalpha() for character in str(source.get("postcode") or "")):
            counts["postcode_alphanumeric"] += written
        source_identity, target_identity = identities[index]
        counts[f"source_profiles_{source_identity.split(':', 1)[0]}"] += 1
        counts[f"target_profiles_{target_identity.split(':', 1)[0]}"] += 1
    if prefix_profiles > 1:
        counts[f"documents_persons_{persons_label(persons)}"] += 1
        counts["wrapped_documents"] += persons > prefix_profiles
        counts["distractor_profiles"] += len(distractors)
        # A position below the last person's that no slot reaches: the order
        # persons number every value, so only a slot the plan dropped leaves one.
        counts["persona_gaps"] += sum(index < max(by_index, default=-1) for index in distractors)
    prefix = [pairs[index][1] if pairs[index] is not None else distractors[index][1]
              for index in range(prefix_profiles)]
    prefix_identities = [identities[index][1] if identities[index] is not None
                         else distractors[index][0] for index in range(prefix_profiles)]
    return PreparedDocument(
        text, tuple(slots), tuple(replacements),
        tuple(identities[index][0] for index in sorted(by_index)),
        tuple(prefix_identities), tuple(prefix), style, counts,
    ), Counter()


_Pair = tuple[Mapping[str, Any], Mapping[str, Any]]


def _draw_pairs(pool: ProfilePool, rng: random.Random, split: str,
                by_index: Mapping[int, Sequence[Slot]], prefix_profiles: int,
                ) -> tuple[list[_Pair | None], list[tuple[str, str] | None]]:
    """A source and a target profile for every prefix position a person renders.

    Positions are drawn in order, source before target, each identity distinct
    from every one drawn before it. ``ProfilePool.sample`` raises
    ``RuntimeError`` when no profile fits.
    """
    keys_by_index = {index: {key for slot in members for key in distinct_keys(slot.pii_type)}
                     for index, members in by_index.items()}
    shared = Counter(key for keys in keys_by_index.values() for key in keys)
    taken: dict[str, dict[str, set[str]]] = {
        side: {key: set() for key, count in shared.items() if count > 1}
        for side in ("source", "target")
    }
    pairs: list[_Pair | None] = [None] * prefix_profiles
    identities: list[tuple[str, str] | None] = [None] * prefix_profiles
    drawn: set[str] = set()
    for index in sorted(by_index):
        required = sorted({field for slot in by_index[index]
                           for field in required_fields(slot.pii_type)})
        contested = sorted(keys_by_index[index] & set(taken["source"]))
        side_draws = []
        for side in ("source", "target"):
            match = _Unshared(contested, taken[side]) if contested else None
            identity, profile = pool.sample(rng, split, required, exclude=drawn,
                                            match=match)
            drawn.add(identity)
            for key in contested:
                taken[side][key].add(distinct_value(profile, key))
            side_draws.append((identity, profile))
        (source_identity, source), (target_identity, target) = side_draws
        pairs[index] = (source, target)
        identities[index] = (source_identity, target_identity)
    return pairs, identities


def _draw_distractors(pool: ProfilePool, rng: random.Random, split: str,
                      pairs: Sequence[_Pair | None],
                      identities: Sequence[tuple[str, str] | None],
                      ) -> dict[int, tuple[str, Mapping[str, Any]]]:
    """A target profile for every prefix position no person renders, after the pairs."""
    drawn = {identity for pair in identities if pair is not None for identity in pair}
    distractors: dict[int, tuple[str, Mapping[str, Any]]] = {}
    for index, pair in enumerate(pairs):
        if pair is None:
            identity, profile = pool.sample(rng, split, (), exclude=drawn)
            drawn.add(identity)
            distractors[index] = (identity, profile)
    return distractors


def _birth_dates(by_index: Mapping[int, Sequence[Slot]], pairs: Sequence[_Pair | None],
                 identities: Sequence[tuple[str, str] | None], style: DocumentStyle,
                 counts: Counter) -> dict[int, tuple[str | None, str | None]]:
    """Each dated pair's birth dates in the document's layout, ``None`` where left verbatim."""
    dates: dict[int, tuple[str | None, str | None]] = {}
    for index in sorted(by_index):
        if not any(slot.pii_type == "date_of_birth" for slot in by_index[index]):
            continue
        (source, target), (source_identity, target_identity) = pairs[index], identities[index]
        source_date = birth_date(source, source_identity, style)
        target_date = birth_date(target, target_identity, style)
        if source_date is None or target_date is None:
            # One side unreadable means the pair would be written in two
            # different layouts, so neither is reformatted and this pair keeps
            # the pool's own renderings on both sides.
            counts["date_format_fallback"] += 1
            source_date = target_date = None
        dates[index] = (source_date, target_date)
    return dates


__all__ = [
    "DISTINCT_KEYS",
    "DocumentStyle",
    "PreparedDocument",
    "birth_date",
    "distinct_keys",
    "distinct_value",
    "draw_style",
    "persons_label",
    "prepare_document",
    "profile_index",
    "slot_value",
    "style_counts",
]
