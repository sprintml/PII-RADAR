"""Adding an IP-address slot to a planned template, at a random word gap.

The corpora barely annotate IP addresses -- 17 in OpenPII's 1.31M documents and
4,712 in Privasis-Zero's 1.29M, against 1.82M phone numbers -- so the mixture
teaches the gate almost nothing about them. `--insert-ip` gives every document
one more slot of type ``ip_address`` before any profile is drawn: the slot is
then rendered from the source and the target profile like every other, so it
is an edit like every other.

The slot goes in front of a word drawn uniformly over the text, with a space
after it and nothing else: no label, no bracket, no line of its own. The model
has to read the address off its own shape, which is how the address stands in
prose and logs, where an ``IP:`` label is the exception. An earlier build
labelled every insertion (``IP address: <IP_ADDRESS>``, ``(IP: <IP_ADDRESS>)``)
and the model trained on it wrote the profile's phone number wherever a bare
address stood.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import replace

from ..contracts import PII_TAXONOMY_FIELDS
from .planning import Slot

IP_FIELD = PII_TAXONOMY_FIELDS["IP_ADDRESS"]
# What the filled template holds where the slot is; replaced by both profiles'
# values at render time, so it never reaches a row.
IP_PLACEHOLDER = "<IP_ADDRESS>"


def word_starts(text: str, slots: Sequence[Slot]) -> list[int]:
    """Positions a word starts at, outside every slot's placeholder."""
    starts = [
        position for position in range(len(text))
        if not text[position].isspace() and (position == 0 or text[position - 1].isspace())
    ]
    return [position for position in starts
            if not any(slot.start < position < slot.end for slot in slots)]


def insert_ip_slot(text: str, slots: Sequence[Slot], *,
                   rng: random.Random) -> tuple[str, list[Slot]]:
    """Add one ``ip_address`` slot in front of a word drawn uniformly.

    Returns the new text and every slot in its new coordinates, the IP slot
    among them, in document order.
    """
    candidates = word_starts(text, slots)
    if not candidates:
        raise ValueError("the template holds no word to put an IP address in front of")
    position = candidates[rng.randrange(len(candidates))]
    inserted = f"{IP_PLACEHOLDER} "
    moved = [replace(slot, start=slot.start + len(inserted), end=slot.end + len(inserted))
             if slot.start >= position else slot for slot in slots]
    ip_slot = Slot(position, position + len(IP_PLACEHOLDER), IP_FIELD, "")
    new_slots = sorted([*moved, ip_slot], key=lambda slot: (slot.start, slot.end))
    return text[:position] + inserted + text[position:], new_slots


__all__ = ["IP_FIELD", "IP_PLACEHOLDER", "insert_ip_slot", "word_starts"]
