"""Taxonomy coverage and label lookup."""

import pytest

from src.detection_bench.openpii_corpus.constants import ADDRESS_LABEL, TARGET_LABELS, UNIFIED_NAME_LABEL
from src.detection_bench.pii_quality.taxonomy import (
    CHECKABLE_KINDS,
    CONSENSUS_KINDS,
    UNCHECKABLE_KINDS,
    Kind,
    kind_for,
)


@pytest.mark.parametrize("label", [*TARGET_LABELS, UNIFIED_NAME_LABEL, ADDRESS_LABEL])
def test_every_gold_corpus_label_maps_to_a_kind(label):
    assert kind_for("corpora", label) is not Kind.UNCHECKABLE


def test_every_kind_belongs_to_exactly_one_bucket():
    buckets = (CHECKABLE_KINDS, CONSENSUS_KINDS, UNCHECKABLE_KINDS)
    for kind in Kind:
        memberships = sum(kind in bucket for bucket in buckets)
        assert memberships == 1, f"{kind} is in {memberships} buckets"


def test_unmapped_labels_become_uncheckable_and_are_recorded():
    warned: set[str] = set()
    assert kind_for("corpora", "SOMETHING_NEW", warned=warned) is Kind.UNCHECKABLE
    assert "corpora:SOMETHING_NEW" in warned


def test_kind_lookup_is_case_insensitive():
    assert kind_for("nemotron", "FIRST_NAME") is Kind.PERSON_NAME
    assert kind_for("corpora", "email") is Kind.EMAIL
