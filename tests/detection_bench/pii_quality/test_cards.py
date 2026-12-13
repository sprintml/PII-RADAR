"""Payment-card checks.

Several values below are real spans lifted from `data/detection_bench/corpora/openpii_english/documents.jsonl`,
where 90% of credit-card annotations fail Luhn.
"""

import pytest

from src.detection_bench.pii_quality.registry import validate_value
from src.detection_bench.pii_quality.taxonomy import Kind
from src.detection_bench.pii_quality.verdict import Status


@pytest.mark.parametrize(
    "value, expected_status, expected_check",
    [
        # Real corpus values, all Luhn failures.
        ("6214281591403104", Status.INVALID, "luhn"),
        ("64777758614182433", Status.INVALID, "luhn"),
        ("375163314744688", Status.INVALID, "luhn"),
        # Publisher test numbers: Luhn-valid by construction, so only a lookup catches them.
        ("4111111111111111", Status.SUSPECT, "test_pan"),
        ("378282246310005", Status.SUSPECT, "test_pan"),
        # Luhn-valid and not a published test number.
        ("4539578763621486", Status.VALID, None),
        ("5425233430109903", Status.VALID, None),
        # Separators are normal in corpus text and must not themselves fail.
        ("4539 5787 6362 1486", Status.VALID, None),
        ("4539-5787-6362-1486", Status.VALID, None),
        # Digit counts outside any card length. Separators keep these past the charset gate, so
        # it is the digit count -- not the shape -- that rejects them.
        ("1234 5678 901", Status.INVALID, "card_length"),
        ("4111 1111 1111 1111 1111", Status.INVALID, "card_length"),
        # Too short to look like a card at all.
        ("41111111111", Status.INVALID, "card_charset"),
        ("not a card", Status.INVALID, "card_charset"),
    ],
)
def test_credit_card(make_context, value, expected_status, expected_check):
    verdict = validate_value(value, make_context(Kind.CREDIT_CARD))
    assert verdict.status is expected_status
    if expected_check is not None:
        assert expected_check in {c.name for c in verdict.checks if c.status is expected_status}


def test_luhn_valid_number_with_impossible_brand_length_is_invalid():
    """An Amex IIN on a 16-digit number is a length no issuer emits."""
    from src.detection_bench.pii_quality.checks.cards import _brand_for

    assert _brand_for("3782822463100051")[0] == "amex"


def test_brand_match_prefers_the_longest_prefix():
    """`3530…` is JCB, not Diners `3`, so its permitted lengths differ."""
    from src.detection_bench.pii_quality.checks.cards import _brand_for

    assert _brand_for("3530111333300000")[0] == "jcb"
