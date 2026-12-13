"""Replacement outcomes: the three-way rule over verifiable kinds, the pooled frames, the reference row, tables, figures."""

import matplotlib

matplotlib.use("Agg")

import pandas as pd
import pytest

from src.detection_bench.benchmarks import replaced_spans as rs
from src.detection_bench.benchmarks import structural_checks as sc
from src.detection_bench.benchmarks.surrogate_outcomes import (
    ALL_KINDS,
    CATEGORIES,
    CATEGORY,
    CATEGORY_COLORS,
    INVALID,
    PLACEHOLDER_TOKEN,
    REASON,
    SPANS,
    VALID,
    accepted_shares,
    build,
    categorize,
    classify,
    display_names,
    ordered,
    outcome_frame,
    reason_table,
    share_table,
    valid_pivot,
)
from src.detection_bench.benchmarks.variety import GOLD
from src.detection_bench.common.plot_utils import COLORS_LIST, INVALID_COLOR, PLACEHOLDER_COLOR

MANY = 60


@pytest.mark.parametrize(
    ("surrogate", "label", "expected"),
    [
        ("anonymized_email_001@example.com", "EMAIL", (PLACEHOLDER_TOKEN, PLACEHOLDER_TOKEN)),
        ("Molly Valencia", "EMAIL", (INVALID, "TEXT")),
        ("1984-03-12", "EMAIL", (INVALID, "DATE")),
        ("anna.carter@northwind.org", "EMAIL", (VALID, sc.VALID)),
        ("555-1234", "PHONE", (INVALID, sc.PHONE_DIGITS)),
        ("(415) 867-5309", "PHONE", (VALID, sc.VALID)),
        ("4532 778 81290 4471", "CREDIT_CARD", (INVALID, sc.CARD_GROUPING)),
        ("4532 7788 1290 4471", "CREDIT_CARD", (VALID, sc.VALID)),
        ("192.168.1.1", "IPV4", (VALID, sc.VALID)),
    ],
)
def test_categorize(surrogate, label, expected):
    assert categorize(surrogate, label) == expected


def test_an_ssn_slot_of_a_non_us_identity_takes_its_national_id():
    danish = sc.identity_countries(identity=("DK",))
    assert categorize("251150-1160", "SSN") == (INVALID, "PHONE"), "no country: only an SSN's shape"
    assert categorize("251150-1160", "SSN", countries=danish) == (VALID, sc.AS_NATIONAL_ID)
    assert categorize("123-45-6789", "SSN", countries=danish) == (VALID, sc.VALID)
    assert categorize("1234567890123456789", "SSN", countries=danish) == (INVALID, sc.ID_LENGTH)
    assert categorize("+45 25115011", "SSN", countries=danish)[0] == INVALID, "a phone is no national ID"
    assert categorize("XXX-XX-XXXX", "SSN", countries=danish) == (PLACEHOLDER_TOKEN, PLACEHOLDER_TOKEN)


def test_an_ip_slot_takes_an_address_of_either_version():
    assert categorize("3a5b:fa1c:795a::9b50:3b27:d7fb", "IPV4") == (VALID, sc.AS_OTHER_VERSION)
    assert categorize("8.8.8.8", "IPV6") == (VALID, sc.AS_OTHER_VERSION)
    assert categorize("8.8.8.8", "IPV4") == (VALID, sc.VALID)
    assert categorize("fe80::1", "IPV4") == (VALID, sc.AS_OTHER_VERSION), "a link-local address counts too"
    assert categorize("2747a1f9:18e2:7", "IPV4")[0] == INVALID, "a broken copy is an address of neither version"


def _span(scrubber, label, surrogate, *, benchmark="spy_legal", identity="", language="en", sample_id="d:1"):
    return {
        rs.BENCHMARK: benchmark,
        rs.SCRUBBER: scrubber,
        rs.SAMPLE_ID: sample_id,
        rs.LANGUAGE: language,
        rs.REGION: None,
        rs.LOCALE: None,
        rs.IDENTITY: identity,
        rs.LABEL: label,
        rs.GOLD: "gold",
        rs.OUTCOME: "regenerated",
        rs.SURROGATE: surrogate,
    }


def _gold(label, value, *, benchmark="spy_legal"):
    return {
        rs.BENCHMARK: benchmark,
        rs.SAMPLE_ID: "d:1",
        rs.LANGUAGE: "en",
        rs.REGION: None,
        rs.LOCALE: None,
        rs.LABEL: label,
        rs.VALUE: value,
    }


def test_classify_no_longer_reads_the_row_context_for_a_phone():
    # The Danish number used to need its own identity to be checkable at all. The relaxed rule counts digits, so
    # both rows read the same and only a wrong digit count is left to fail.
    spans = pd.DataFrame(
        [
            _span("radar_lora_2x", "PHONE", "40 17 08 17", identity="DK"),
            _span("anonymizer_4b", "PHONE", "40 17 08 17"),
            _span("anonymizer_4b", "PHONE", "555-1234"),
            _span("anonymizer_4b", "EMAIL", "ada@northwind.org"),
        ]
    )
    classified = classify(spans, value=rs.SURROGATE)
    assert list(classified[CATEGORY]) == [VALID, VALID, INVALID, VALID]
    assert list(classified[REASON]) == [sc.VALID, sc.VALID, sc.PHONE_DIGITS, sc.VALID]
    gold = classify(pd.DataFrame([_gold("PHONE", "06 12 34 56 78") | {rs.LANGUAGE: "fr"}]), value=rs.VALUE)
    assert list(gold[CATEGORY]) == [VALID], "the gold frame has no identity column"


def test_classify_reads_the_identity_of_an_ssn_slot():
    spans = pd.DataFrame(
        [
            _span("radar_lora_2x", "SSN", "251150-1160", identity="DK"),
            _span("anonymizer_4b", "SSN", "251150-1160"),
            _span("anonymizer_4b", "SSN", "251150-1160", language="da"),
            _span("radar_lora_2x", "SSN", "911871927", identity="US"),
        ]
    )
    classified = classify(spans, value=rs.SURROGATE)
    # The identity still decides the Danish number. The US row no longer does anything: nine digits satisfy the
    # relaxed SSN rule outright, whatever the SSA would make of the 911 area.
    assert list(classified[CATEGORY]) == [VALID, INVALID, VALID, VALID]
    assert list(classified[REASON]) == [sc.AS_NATIONAL_ID, "PHONE", sc.AS_NATIONAL_ID, sc.VALID]
    gold = classify(pd.DataFrame([_gold("SSN", "1 86 12 86803 001 13") | {rs.LANGUAGE: "fr"}]), value=rs.VALUE)
    assert list(gold[REASON]) == [sc.AS_NATIONAL_ID], "a French document's own NIR"


def test_accepted_shares_split_the_valid_values_of_the_ssn_and_ip_slots():
    spans = pd.DataFrame(
        [
            *[_span("radar_lora_2x", "SSN", "251150-1160", identity="DK") for _ in range(3)],
            _span("radar_lora_2x", "SSN", "123-45-6789", identity="DK"),
            # Three-two-three: the only way an SSN span fails now is by not being shaped like one.
            *[_span("anonymizer_4b", "SSN", "000-00-000") for _ in range(2)],
            _span("radar_lora_2x", "IPV4", "8.8.8.8"),
            _span("radar_lora_2x", "IPV4", "3a5b:fa1c:795a::9b50:3b27:d7fb"),
            _span("radar_lora_2x", "EMAIL", "ada@northwind.org"),
        ]
    )
    shares = accepted_shares(outcome_frame(classify(spans, value=rs.SURROGATE)))
    assert list(shares.columns) == [
        ("SSN", sc.VALID),
        ("SSN", sc.AS_NATIONAL_ID),
        ("SSN", SPANS),
        ("IPV4", sc.VALID),
        ("IPV4", sc.AS_OTHER_VERSION),
        ("IPV4", SPANS),
    ], "a group per kind with spans whose slot takes an alternative"
    assert shares.loc["radar_lora_2x", ("SSN", sc.AS_NATIONAL_ID)] == pytest.approx(0.75)
    assert shares.loc["radar_lora_2x", ("SSN", sc.VALID)] == pytest.approx(0.25)
    anonymizer = shares.loc["anonymizer_4b"]
    assert anonymizer[[("SSN", sc.VALID), ("SSN", sc.AS_NATIONAL_ID)]].sum() == 0 and anonymizer[("SSN", SPANS)] == 2
    assert shares.loc["radar_lora_2x", ("IPV4", sc.AS_OTHER_VERSION)] == pytest.approx(0.5)
    assert pd.isna(anonymizer[("IPV4", SPANS)]), "no IP span of this system"


@pytest.fixture
def spans() -> pd.DataFrame:
    rows = [
        *[_span("anonymizer_4b", "PHONE", "555-1234") for _ in range(MANY)],
        *[_span("anonymizer_4b", "EMAIL", "anonymized_email_1@example.com") for _ in range(4)],
        *[_span("anonymizer_4b", "EMAIL", "Molly Valencia") for _ in range(2)],
        *[_span("radar_lora_2x", "EMAIL", "ada@northwind.org") for _ in range(MANY)],
        *[_span("radar_lora_2x", "PHONE", "(415) 867-5309") for _ in range(MANY)],
        _span("radar_lora_2x", "PERSON_NAME", "Ada Lovelace"),
    ]
    return pd.DataFrame(rows)


@pytest.fixture
def gold() -> pd.DataFrame:
    return pd.DataFrame(
        [
            *[_gold("EMAIL", "bo.li@northwind.org") for _ in range(MANY)],
            *[_gold("PHONE", "(415) 867-5309", benchmark="spy_medical") for _ in range(MANY)],
            _gold("PERSON_NAME", "Bo Li"),
        ]
    )


KINDS = ("EMAIL", "PHONE")
NAMES = {"anonymizer_4b": "Anonymizer 4B", "radar_lora_2x": "PII-RADAR"}


def test_outcome_frame_and_shares(spans, gold):
    classified = classify(spans[spans[rs.LABEL].isin(KINDS)], value=rs.SURROGATE)
    frame = outcome_frame(classified)
    pooled = share_table(frame)
    anonymizer = pooled.loc["anonymizer_4b"]
    assert anonymizer[SPANS] == MANY + 6
    assert anonymizer[list(CATEGORIES)].sum() == pytest.approx(1.0)
    assert anonymizer[PLACEHOLDER_TOKEN] == pytest.approx(4 / (MANY + 6))
    assert anonymizer[INVALID] == pytest.approx((MANY + 2) / (MANY + 6)) and anonymizer[VALID] == 0
    assert pooled.loc["radar_lora_2x", VALID] == pytest.approx(1.0)


def test_valid_pivot_blanks_small_cells_and_pools_the_kinds(spans):
    frame = outcome_frame(classify(spans[spans[rs.LABEL].isin(KINDS)], value=rs.SURROGATE))
    pivot = valid_pivot(frame, kinds=KINDS, min_spans=10)
    assert list(pivot.index) == [*KINDS, ALL_KINDS]
    assert pd.isna(pivot.loc["EMAIL", "anonymizer_4b"]), "six e-mail spans are under the cell minimum"
    assert pivot.loc["PHONE", "anonymizer_4b"] == pytest.approx(0.0)
    assert pivot.loc[ALL_KINDS, "anonymizer_4b"] == pytest.approx(0.0)
    assert pivot.loc[ALL_KINDS, "radar_lora_2x"] == pytest.approx(1.0)


def test_reason_table_names_the_broken_rules(spans):
    frame = outcome_frame(classify(spans[spans[rs.LABEL].isin(KINDS)], value=rs.SURROGATE))
    reasons = reason_table(frame).set_index([rs.SCRUBBER, rs.LABEL, "rank"])
    phone = reasons.loc[("anonymizer_4b", "PHONE", 1)]
    assert phone[REASON] == sc.RULE_NAMES[sc.PHONE_DIGITS] and phone["share"] == pytest.approx(1.0)
    email = reasons.xs(("anonymizer_4b", "EMAIL"), level=[0, 1])
    assert list(email[REASON]) == ["placeholder", "shaped like text"]
    assert ("radar_lora_2x", "EMAIL", 1) not in reasons.index, "valid surrogates have no reason"


def test_ordered_puts_gold_last_and_unknown_tags_after_the_order():
    table = pd.DataFrame({VALID: [0.1, 0.2, 0.3]}, index=[GOLD, "anonymizer_4b", "radar_lora_2x"])
    assert list(ordered(table, ["radar_lora_2x"]).index) == ["radar_lora_2x", "anonymizer_4b", GOLD]


def test_build_tables_and_figures(spans, gold):
    outcomes = build(spans, gold, kinds=KINDS, order=["anonymizer_4b", "radar_lora_2x"], names=NAMES, min_cell_spans=10)
    assert list(outcomes.pooled.index) == ["anonymizer_4b", "radar_lora_2x", GOLD]
    assert set(outcomes.spans[rs.LABEL]) == set(KINDS), "names are not verifiable"
    assert outcomes.pooled.loc[GOLD, VALID] == pytest.approx(1.0)
    assert r"\label{tab:replacement-outcomes}" in outcomes.latex and "Anonymizer 4B" in outcomes.latex
    assert r"\textbf{100.0}" in outcomes.latex, "PII-RADAR's valid share is the best among the systems"
    assert "Placeholder" in outcomes.latex and "Invalid" in outcomes.latex
    assert "Wrong shape" not in outcomes.latex and "Fails validator" not in outcomes.latex
    assert list(outcomes.pooled.columns)[:3] == list(CATEGORIES)
    assert r"\label{tab:replacement-validity}" in outcomes.valid_latex and "All verifiable" in outcomes.valid_latex
    ax = outcomes.bars.axes[0]
    assert ax.get_ylim() == (0.0, 100.0), "the columns stand on the x axis"
    assert [tick.get_text() for tick in ax.get_xticklabels()] == ["Anonymizer 4B", "PII-RADAR", "Ground Truth"]
    assert [figure.axes[0].get_title() for figure in outcomes.kind_bars.values()] == ["E-mail", "Phone"]
    panel = outcomes.kind_bars["EMAIL"].axes[0]
    assert [tick.get_text() for tick in panel.get_yticklabels()] == ["Anonymizer 4B", "PII-RADAR", "Ground Truth"]
    assert [text.get_text() for text in ax.get_legend().get_texts()] == ["Placeholder", "Invalid", "Valid"]
    assert outcomes.accepted.empty, "no SSN or IP span among the kinds"


def test_build_refuses_kinds_without_a_rule(spans, gold):
    with pytest.raises(ValueError, match="No structural rule"):
        build(spans, gold, kinds=("PERSON_NAME",), order=[], names=NAMES)


def test_display_names_and_colors():
    assert display_names(NAMES)[GOLD] == "Ground Truth"
    assert set(CATEGORY_COLORS) == set(CATEGORIES) == {PLACEHOLDER_TOKEN, INVALID, VALID}
    assert set(CATEGORY_COLORS.values()) <= {*COLORS_LIST, PLACEHOLDER_COLOR, INVALID_COLOR}
