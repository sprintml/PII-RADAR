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

The word is at least ``MIN_WORDS_FROM_PII`` words away from every slot of the
plan on either side, so the address never splits a postal address or sits
right against another value; a word is one Qwen token at least, so that many
tokens separate them too. A template too dense in PII to hold such a word is
not given an address (``ValueError``), and the build skips it.

In a document whose slots carry order persons the inserted address is person
1's. That keeps the order: it renders person 1's address, which is either the
document's only IP address or the value its first one already writes.
"""

from __future__ import annotations

import random
import re
from collections.abc import Sequence
from dataclasses import replace

from ..contracts import PII_TAXONOMY_FIELDS
from .planning import Slot

IP_FIELD = PII_TAXONOMY_FIELDS["IP_ADDRESS"]
# What the filled template holds where the slot is; replaced by both profiles'
# values at render time, so it never reaches a row.
IP_PLACEHOLDER = "<IP_ADDRESS>"
# Words strictly between the inserted address and the nearest other slot.
MIN_WORDS_FROM_PII = 5

WORD = re.compile(r"\S+")


def word_starts(text: str, slots: Sequence[Slot]) -> list[int]:
    """Positions a word starts at with ``MIN_WORDS_FROM_PII`` words between it and every slot."""
    words = [(match.start(), match.end()) for match in WORD.finditer(text)]
    occupied = {index for index, (start, end) in enumerate(words)
                for slot in slots if slot.start < end and start < slot.end}
    # The address becomes word ``index``; a slot's word after it moves up one.
    return [start for index, (start, _) in enumerate(words)
            if all(index - word > MIN_WORDS_FROM_PII if word < index
                   else word - index >= MIN_WORDS_FROM_PII for word in occupied)]


def insert_ip_slot(text: str, slots: Sequence[Slot], *,
                   rng: random.Random) -> tuple[str, list[Slot]]:
    """Add one ``ip_address`` slot in front of a word drawn uniformly.

    Returns the new text and every slot in its new coordinates, the IP slot
    among them, in document order. Raises ``ValueError`` when no word of the
    text is far enough from every slot.
    """
    candidates = word_starts(text, slots)
    if not candidates:
        raise ValueError(f"no word is {MIN_WORDS_FROM_PII} words clear of every PII slot")
    position = candidates[rng.randrange(len(candidates))]
    inserted = f"{IP_PLACEHOLDER} "
    moved = [replace(slot, start=slot.start + len(inserted), end=slot.end + len(inserted))
             if slot.start >= position else slot for slot in slots]
    ip_slot = Slot(position, position + len(IP_PLACEHOLDER), IP_FIELD, "")
    new_slots = sorted([*moved, ip_slot], key=lambda slot: (slot.start, slot.end))
    return text[:position] + inserted + text[position:], new_slots


__all__ = ["IP_FIELD", "IP_PLACEHOLDER", "MIN_WORDS_FROM_PII", "insert_ip_slot", "word_starts"]
