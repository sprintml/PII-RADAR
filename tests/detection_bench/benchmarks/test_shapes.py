"""Shape verdicts, the looks-like classifier and placeholder detection for regenerated values."""

import pytest

from src.detection_bench.benchmarks import eval as bench_eval
from src.detection_bench.benchmarks.labels import PASSTHROUGH_GOLD_LABELS
from src.detection_bench.benchmarks.radar import (
    KEY_SEP,
    LLM_REPLACEMENTS_COLUMN,
    OPENPIPE_REPLACEMENTS_COLUMN,
    RADAR_REPLACEMENTS_COLUMN,
)
from src.detection_bench.benchmarks.shapes import (
    LOOKS_LIKE_ORDER,
    NO_KIND,
    OTHER_SHAPE,
    SAME_TYPE,
    SHAPE_RE_BY_KIND,
    UNCHECKED,
    is_placeholder,
    looks_like,
    shape_verdict,
)
from src.detection_bench.pii_quality.taxonomy import Kind


@pytest.mark.parametrize(
    ("candidate", "label", "verdict"),
    [
        ("anna.carter@example.org", "EMAIL", SAME_TYPE),
        ("ada [at] x [dot] org", "EMAIL", SAME_TYPE),
        ("ada (at) x (dot) org", "EMAIL", SAME_TYPE),
        ("ada [at] x . org", "EMAIL", SAME_TYPE),
        ("ada @ x . org", "EMAIL", OTHER_SHAPE),
        ("Anna Carter", "EMAIL", OTHER_SHAPE),
        ("657)961-0482", "PHONE", SAME_TYPE),
        ("+49 30 123456", "PHONE", SAME_TYPE),
        ("tel:+46-11-395-84", "PHONE", SAME_TYPE),
        ("12345", "PHONE", OTHER_SHAPE),
        ("4111 1111 1111 1111", "CREDIT_CARD", SAME_TYPE),
        ("394-51-5987", "CREDIT_CARD", OTHER_SHAPE),
        ("4111", "CREDIT_CARD", OTHER_SHAPE),
        ("10.1.2.3", "IPV4", SAME_TYPE),
        ("10.1.2.300", "IPV4", OTHER_SHAPE),
        ("2001:db8::1", "IPV6", SAME_TYPE),
        ("2001:zz::1", "IPV6", OTHER_SHAPE),
        ("00:1A:2B:3C:4D:5E", "MAC", SAME_TYPE),
        ("394-51-5987", "SSN", SAME_TYPE),
        ("394515987", "SSN", SAME_TYPE),
        ("39-451-5987", "SSN", OTHER_SHAPE),
        ("DE89 3704 0044 0532 0130 00", "IBAN", SAME_TYPE),
        ("DE89", "IBAN", OTHER_SHAPE),
        ("XDRB32436821636795", "GENERIC_ID", SAME_TYPE),
        ("ABCD", "GENERIC_ID", OTHER_SHAPE),
        ("P1234567", "PASSPORT", SAME_TYPE),
        ("1963-09-09", "DATE", SAME_TYPE),
        ("12 mars 2024", "DATE", SAME_TYPE),
        ("March 3rd, 2024", "DOB", SAME_TYPE),
        ("Tuesday", "DATE", OTHER_SHAPE),
        ("10:30 pm", "TIME", SAME_TYPE),
        ("https://x.org/a?b=1", "URL", SAME_TYPE),
        ("www.example.com", "URL", SAME_TYPE),
        ("192.168.0.1", "URL", OTHER_SHAPE),
        ("mjones88", "USERNAME", SAME_TYPE),
        ("m jones", "USERNAME", OTHER_SHAPE),
        ("34", "AGE", SAME_TYPE),
        ("34 years old", "AGE", SAME_TYPE),
        ("121", "AGE", OTHER_SHAPE),
        ("SW1A 1AA", "ZIPCODE", SAME_TYPE),
        ("Berlin", "ZIPCODE", OTHER_SHAPE),
        ("12b", "BUILDING_NUMBER", SAME_TYPE),
        ("Anna Carter", "PERSON_NAME", SAME_TYPE),
        ("Dr. Anna Carter", "PERSON_NAME", SAME_TYPE),
        ("a b c d e f g", "PERSON_NAME", OTHER_SHAPE),
        ("Anna 2", "PERSON_NAME", OTHER_SHAPE),
        ("Springfield", "CITY", SAME_TYPE),
        ("Springfield", "ADDRESS", OTHER_SHAPE),
        ("9 Elm Road", "ADDRESS", SAME_TYPE),
        ("12/26", "CARD_EXPIRY", SAME_TYPE),
        ("", "PHONE", OTHER_SHAPE),
        ("x" * 200, "PERSON_NAME", OTHER_SHAPE),
    ],
)
def test_shape_verdict(candidate, label, verdict):
    assert shape_verdict(candidate, label) == verdict


@pytest.mark.parametrize("label", ["OCCUPATION", "ORGANIZATION", "OTHER_EVENT", "FREE_TEXT", "GENDER", "NOT_A_LABEL"])
def test_kinds_without_a_shape_are_unchecked(label):
    assert shape_verdict("anything", label) == UNCHECKED


@pytest.mark.parametrize(
    ("candidate", "kind"),
    [
        ("394-51-5987", "SSN"),
        ("657)961-0482", "PHONE"),
        ("1963-09-09", "DATE"),
        ("anna@x.org", "EMAIL"),
        ("https://x.org", "URL"),
        ("10.1.2.3", "IPV4"),
        ("4111 1111 1111 1111", "CREDIT_CARD"),
        ("Anna Carter", "PERSON_NAME"),
        ("9 Elm Road", "ADDRESS"),
        ("34", "AGE"),
        ("", NO_KIND),
        ("!!!", NO_KIND),
    ],
)
def test_looks_like_names_the_narrowest_matching_kind(candidate, kind):
    assert looks_like(candidate) == kind


@pytest.mark.parametrize(
    "candidate",
    [
        "anonymized_phone1",
        "anonymized_email_1@example.com",
        "anonuser1@example.com",
        "ANON_DATE_1",
        "ANON_ACCT_001",
        "SynthLocation_001",
        "Synthetic_Location_1",
        "Synthville",
        "Synthetic Residential Address",
        "dummy_email_1",
        "dummy@domain.com",
        "user_7",
        "user12345",
        "Phone_Number_1",
        "XXX-XX-XXXX",
        "XXXX XXXX XXXX XXXX",
        "****",
        "[To Be Assigned]",
        "[Name]",
        "<name>",
        "[MASKED_PERSON]",
        "Jane Doe",
        "John Doe",
        "Anonymized Phone Number",
        "N/A",
        "Fake Street 1",
    ],
)
def test_placeholders_are_recognised(candidate):
    assert is_placeholder(candidate)


@pytest.mark.parametrize(
    "candidate",
    [
        "Anna Carter",
        "6789 1234 5678 9012",
        "mary.jones@gmail.com",
        "Springfield",
        "723 Maple Street",
        "1963-09-09",
        "XDRB32436821636795",
        "Test Labs",
        "Greenfield Art Institute",
        "555-123-4567",
    ],
)
def test_real_surrogates_are_not_placeholders(candidate):
    assert not is_placeholder(candidate)


def test_shape_table_names_only_known_labels():
    known = {kind.name for kind in Kind} | PASSTHROUGH_GOLD_LABELS
    assert set(SHAPE_RE_BY_KIND) <= known
    assert set(LOOKS_LIKE_ORDER) <= set(SHAPE_RE_BY_KIND)
    assert len(set(LOOKS_LIKE_ORDER)) == len(LOOKS_LIKE_ORDER)


def test_local_constants_match_their_sources():
    from src.detection_bench.pii_detect.openpipe_detector import REPLACEMENTS_COLUMN
    from src.detection_bench.pii_detect.radar import REPLACEMENTS_COLUMN as RADAR_COLUMN

    assert OPENPIPE_REPLACEMENTS_COLUMN == REPLACEMENTS_COLUMN
    assert RADAR_REPLACEMENTS_COLUMN == RADAR_COLUMN
    from src.detection_bench.benchmarks.selection import LEDGERS
    from src.detection_bench.pii_detect.prompted_llm import REPLACEMENTS_COLUMN as LLM_COLUMN

    assert LLM_REPLACEMENTS_COLUMN == LLM_COLUMN
    assert LLM_REPLACEMENTS_COLUMN in LEDGERS
    assert KEY_SEP == bench_eval.KEY_SEP
