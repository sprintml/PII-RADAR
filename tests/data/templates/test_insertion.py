"""Inserting a synthetic IP slot into a planned template."""

import random
import re

import pytest

from src.edit_regen.data.templates.insertion import IP_PLACEHOLDER, MIN_WORDS_FROM_PII, insert_ip_slot
from tests.data.templates.builders import insertions, planned


def _word_gap(text, slots):
    """Words strictly between the IP slot and the nearest other slot."""
    words = [(match.start(), match.end()) for match in re.finditer(r"\S+", text)]
    ip = next(i for i, (a, b) in enumerate(words) if any(
        a <= slot.start < b for slot in slots if slot.pii_type == "ip_address"))
    others = [next(i for i, (a, b) in enumerate(words) if a <= slot.start < b)
              for slot in slots if slot.pii_type != "ip_address"]
    return min(abs(word - ip) - 1 for word in others)


def test_an_inserted_ip_is_one_more_slot_and_every_other_slot_still_holds_its_placeholder():
    text, slots = planned("One two three four five six seven eight nine ten.\n"
                          "Name: <FULL_NAME>\nEmail: <EMAIL>\nCall <PHONE> today.",
                          ["FULL_NAME", "EMAIL", "PHONE"])
    for new_text, new_slots in insertions(text, slots):
        assert [slot.pii_type for slot in new_slots].count("ip_address") == 1
        assert len(new_slots) == len(slots) + 1
        assert new_slots == sorted(new_slots, key=lambda slot: slot.start)
        others = [slot for slot in new_slots if slot.pii_type != "ip_address"]
        assert [new_text[slot.start:slot.end] for slot in others] == [
            text[slot.start:slot.end] for slot in slots]
        ip = next(slot for slot in new_slots if slot.pii_type == "ip_address")
        assert new_text[ip.start:ip.end] == IP_PLACEHOLDER
        assert _word_gap(new_text, new_slots) >= MIN_WORDS_FROM_PII


def test_the_ip_stands_in_front_of_a_word_five_words_clear_of_every_slot():
    words = [*(f"a{i}" for i in range(10)), "<PHONE>", *(f"b{i}" for i in range(12)),
             "<EMAIL>", *(f"c{i}" for i in range(10))]
    text, slots = planned(" ".join(words), ["PHONE", "EMAIL"])
    positions = set()
    for new_text, new_slots in insertions(text, slots):
        ip = next(slot for slot in new_slots if slot.pii_type == "ip_address")
        # Taking the placeholder and its space back out gives the template.
        assert new_text[:ip.start] + new_text[ip.end + 1:] == text
        assert new_text[ip.end] == " "
        assert ip.start == 0 or new_text[ip.start - 1].isspace()
        assert _word_gap(new_text, new_slots) >= MIN_WORDS_FROM_PII
        positions.add(ip.start)
    # The phone is word 10 and the email word 23: in front of a0..a5, b5..b7
    # (words 16..18) or c5..c9 (29..33) leaves five words on each side.
    starts = [match.start() for match in re.finditer(r"\S+", text)]
    assert positions == {starts[i] for i in (*range(6), 16, 17, 18, *range(29, 34))}


def test_a_template_with_no_position_five_words_clear_of_its_slots_is_refused():
    dense, dense_slots = planned("Please call <PHONE> or write to <EMAIL> before noon.",
                                 ["PHONE", "EMAIL"])
    with pytest.raises(ValueError):
        insert_ip_slot(dense, dense_slots, rng=random.Random(0))
