"""PII-RADAR's surrogates against the profile each document was conditioned on."""

import json

import matplotlib

matplotlib.use("Agg")

import pandas as pd
import pytest

from src.detection_bench.benchmarks import radar_conditioning as rc
from src.detection_bench.benchmarks import replaced_spans as rs
from src.detection_bench.benchmarks import surrogate_outcomes as so
from src.detection_bench.common.plot_utils import setup_matplotlib

# The figures are built under the notebook's rcParams, where a layout engine is already in force: a figure with a
# colorbar cannot be handed another one afterwards.
setup_matplotlib()

PROFILE = rs.parse_profile(
    "region:DK; given_name:Karen; last_name:Holm; email:karen.holm(at)mail[dot]dk; date_of_birth:03/14/1971; "
    "national_id:1403714521; tax_id:81234567; credit_card_number:4532778812904471; phone_number:40 17 08 17; "
    "ip_address:3a5b:fa1c:795a::9b50:3b27:d7fb; address:08626 Mosinee Hill; city:Aarhus; postcode:8000; "
    "country:Denmark; sex:female; age:54"
)
OTHER = rs.parse_profile("region:PL; email:jan.nowak@wp.pl; phone_number:+48 512 345 678; national_id:85010112345")


@pytest.mark.parametrize(
    ("surrogate", "kind", "expected"),
    [
        ("karen.holm(at)mail[dot]dk", "EMAIL", rc.EXACT),
        ("Karen.Holm@mail.dk", "EMAIL", rc.REFORMATTED),
        ("+45 40 17 08 17", "PHONE", rc.REFORMATTED),
        ("40170817", "PHONE", rc.REFORMATTED),
        ("1971-03-14", "DOB", rc.REFORMATTED),
        ("14 March 1971", "DOB", rc.REFORMATTED),
        ("4532 7788 1290 4471", "CREDIT_CARD", rc.REFORMATTED),
        ("140371-4521", "NATIONAL_ID", rc.REFORMATTED),
        ("81234567", "NATIONAL_ID", rc.OTHER_FIELD),
        ("81234567", "SSN", rc.EXACT),
        ("3a5b:fa1c:795a:0:0:9b50:3b27:d7fb", "IPV6", rc.REFORMATTED),
        ("karen.holn@mail.dk", "EMAIL", rc.NEAR_COPY),
        ("40 17 08 1", "PHONE", rc.NEAR_COPY),
        ("jan.nowak@wp.pl", "EMAIL", rc.UNRELATED),
        ("1985-01-01", "DOB", rc.UNRELATED),
        ("Karen Holm", "PERSON_NAME", rc.EXACT),
        ("Holm, Karen", "PERSON_NAME", rc.EXACT),
        ("KAREN HOLM", "PERSON_NAME", rc.REFORMATTED),
        ("Karen", "PERSON_NAME", rc.EXACT),
        ("karen.holm", "USERNAME", rc.EXACT),
        ("08626 Mosinee Hill", "ADDRESS", rc.EXACT),
        ("08626 Mosinee Hill, 8000 Aarhus", "ADDRESS", rc.EXACT),
        ("Mosinee Hill", "STREET", rc.EXACT),
        ("Aarhus", "CITY", rc.EXACT),
        ("54", "AGE", rc.EXACT),
        ("Female", "SEX", rc.REFORMATTED),
        ("Mosinee Hil", "STREET", rc.NEAR_COPY),
        ("55", "AGE", rc.UNRELATED),
    ],
)
def test_categorize(surrogate, kind, expected):
    assert rc.categorize(surrogate, kind, [PROFILE]) == expected


def test_every_piece_profile_counts_and_a_missing_field_is_unrelated():
    assert rc.categorize("jan.nowak@wp.pl", "EMAIL", [PROFILE, OTHER]) == rc.EXACT
    no_ip = {field: value for field, value in PROFILE.items() if field != "ip_address"}
    assert rc.categorize("8.8.8.8", "IPV4", [no_ip]) == rc.UNRELATED
    assert not rc.has_field("IPV4", [no_ip]) and rc.has_field("SSN", [no_ip])
    assert rc.categorize("Karen", "EMAIL", [PROFILE]) == rc.OTHER_FIELD, "the given name in an e-mail slot"
    assert rc.categorize("62", "TAX_ID", [{"age": "62"}]) == rc.UNRELATED, "a short value never matches another field"
    assert rc.categorize("1971-03-15", "DOB", [PROFILE]) == rc.UNRELATED, "a date is the profile's day or not"


@pytest.mark.parametrize(
    ("surrogate", "language", "expected"),
    [
        ("22. Julio 1959", "de", rc.REFORMATTED),
        ("22. Juli 1959", "de", rc.REFORMATTED),
        ("23. Julio 1959", "de", rc.UNRELATED),
    ],
)
def test_a_date_in_another_language_than_the_document_is_still_read(surrogate, language, expected):
    assert rc.categorize(surrogate, "DOB", [{"date_of_birth": "22 Jul 1959"}], language=language) == expected


def test_canonical_forms():
    assert rc.canonical("+45 40 17 08 17", "PHONE", "DK") == rc.canonical("40170817", "PHONE", "DK") == "+4540170817"
    assert rc.canonical("a [at] b [dot] org", "EMAIL") == "a@b.org"
    assert rc.canonical("3A5B:FA1C:795A:0:0:9B50:3B27:D7FB", "IPV6") == "3a5b:fa1c:795a::9b50:3b27:d7fb"
    assert rc.canonical("03/14/1971", "DOB") == "1971-03-14"


BENCHMARKS = ("spy_legal", "nemotron_test")


def _spans_and_profiles():
    """Four documents per benchmark; every e-mail is its profile's, one phone in each benchmark is not.

    The address slots separate the benchmarks: SPY's surrogates are the profile's `address` (house number and
    street, the way SPY annotates one), Nemotron's are a postal address the profile never stated.
    """
    rows, profiles = [], []
    for benchmark in BENCHMARKS:
        for index in range(4):
            sample_id = f"{benchmark}:{index}"
            email = f"user{index}@mail.dk"
            address = f"{index}8626 Mosinee Hill"
            profiles.append(
                {
                    rs.BENCHMARK: benchmark,
                    rs.SCRUBBER: "radar_lora_2x",
                    rs.SAMPLE_ID: sample_id,
                    rs.PROFILES: json.dumps(
                        [f"region:DK; email:{email}; phone_number:40 17 08 1{index}; address:{address}; city:Aarhus"]
                    ),
                }
            )
            written = address if benchmark == "spy_legal" else f"Vestergade {index}, 8000 Aarhus"
            for label, surrogate in (
                ("EMAIL", email),
                ("PHONE", "+1 202 555 0147" if index == 0 else f"40 17 08 1{index}"),
                ("ADDRESS", written),
            ):
                rows.append(
                    {
                        rs.BENCHMARK: benchmark,
                        rs.SCRUBBER: "radar_lora_2x",
                        rs.SAMPLE_ID: sample_id,
                        rs.LANGUAGE: "en",
                        rs.REGION: None,
                        rs.LOCALE: None,
                        rs.IDENTITY: "DK",
                        rs.LABEL: label,
                        rs.GOLD: "gold",
                        rs.OUTCOME: "regenerated",
                        rs.SURROGATE: surrogate,
                    }
                )
    # A rewriter that states no profile: its rows are left out.
    rows.append({**rows[0], rs.SCRUBBER: "openpipe_radar"})
    return pd.DataFrame(rows), pd.DataFrame(profiles)


def _built(kinds=("EMAIL", "PHONE")):
    spans, profiles = _spans_and_profiles()
    return rc.build(
        spans, profiles, scrubber="radar_lora_2x", kinds=kinds, benchmarks=BENCHMARKS, name="PII-RADAR", min_spans=1
    )


def test_build_reads_own_profiles():
    result = _built()
    assert len(result.frame) == 16 and set(result.frame[rs.SCRUBBER]) == {"radar_lora_2x"}
    own = result.own
    assert own.loc["EMAIL", rc.EXACT] == pytest.approx(1.0)
    assert own.loc["PHONE", rc.EXACT] == pytest.approx(0.75) and own.loc["PHONE", rc.UNRELATED] == pytest.approx(0.25)
    assert own.loc[rc.ALL_KINDS, rc.SPANS] == 16
    summary = result.summary
    assert summary.loc[rc.ALL_KINDS, f"{rc.FROM_PROFILE_SHARE}_{rc.OWN}"] == pytest.approx(14 / 16)
    provenance = result.provenance
    assert provenance.loc["PHONE", f"valid_{rc.COPIED}"] == pytest.approx(1.0), "copied Danish numbers are valid"
    assert provenance.loc["PHONE", f"{rc.SPANS}_{rc.NOT_COPIED}"] == 2
    assert r"\label{tab:radar-conditioning}" in result.latex and "PII-RADAR" in result.latex
    assert [ax.get_title() for ax in result.figure.axes] == [""] * len(rc.READINGS), "one panel per reading, untitled"


def test_build_reads_the_spans_of_a_kind_without_a_structural_rule():
    result = _built(kinds=("EMAIL", "ADDRESS"))
    assert result.own.loc["ADDRESS", rc.SPANS] == 8
    assert result.frame.loc[result.frame[rs.LABEL] == "ADDRESS", rc.VALIDITY].isna().all(), "no rule, no verdict"
    assert "ADDRESS" not in result.provenance.index, "provenance x validity reads the verifiable kinds only"


def test_build_splits_the_reading_by_benchmark():
    result = _built(kinds=("EMAIL", "PHONE", "ADDRESS"))
    shares = result.benchmark_kind
    assert shares.loc["spy_legal", "ADDRESS"] == pytest.approx(1.0), "SPY annotates the address the profile states"
    assert shares.loc["nemotron_test", "ADDRESS"] == pytest.approx(0.0)
    assert shares.loc[rc.ALL_BENCHMARKS, "EMAIL"] == pytest.approx(1.0)
    assert result.benchmark_own.loc["spy_legal", rc.SPANS] == 12
    assert result.benchmark_own.loc[rc.ALL_BENCHMARKS, rc.SPANS] == 24
    assert result.benchmark_summary.loc["spy_legal", f"{rc.FROM_PROFILE_SHARE}_{rc.OWN}"] == pytest.approx(11 / 12)
    assert r"\label{tab:radar-conditioning-benchmark}" in result.benchmark_latex
    assert r"\label{tab:radar-conditioning-benchmark-kind}" in result.benchmark_kind_latex
    assert "SPY (legal)" in result.benchmark_latex, "the benchmarks are named as the other tables name them"


def test_a_thin_benchmark_kind_cell_is_left_empty():
    spans, profiles = _spans_and_profiles()
    result = rc.build(
        spans, profiles, scrubber="radar_lora_2x", kinds=("ADDRESS",), benchmarks=BENCHMARKS, name="PII-RADAR"
    )
    assert result.benchmark_kind.isna().all().all(), "four spans a cell is under the minimum"


def test_build_refuses_a_rewriter_without_profiles():
    spans, profiles = _spans_and_profiles()
    with pytest.raises(ValueError, match="no replaced span"):
        rc.build(spans, profiles, scrubber="openpipe_radar", kinds=("EMAIL",), name="OpenPipe")


def test_colors_and_names_cover_the_categories_and_the_kinds():
    assert set(rc.CATEGORY_COLORS) == set(rc.CATEGORIES) == set(rc.CATEGORY_NAMES)
    assert set(rc.PROFILE_KINDS) == set(rc.FIELDS_BY_KIND) - rc.EXCLUDED_KINDS
    assert set(rc.FIELDS_BY_KIND) <= set(rc.KIND_NAMES)
    assert set(so.KIND_NAMES) <= set(rc.KIND_NAMES), "the validity section's names are kept"
    assert set(rc.DERIVED_BY_KIND) <= set(rc.FIELDS_BY_KIND)
    assert set(rc.VERIFIABLE_PROFILE_KINDS) == set(so.KIND_NAMES)


def test_address_is_left_out_but_its_parts_and_its_field_are_not():
    assert "ADDRESS" not in rc.PROFILE_KINDS
    assert {"STREET", "CITY", "ZIPCODE"} <= set(rc.PROFILE_KINDS)
    # The field still answers the sweep: a city slot that holds the profile's address is another profile field.
    match = rc.match_profile("08626 Mosinee Hill", "CITY", [PROFILE])
    assert (match.category, match.other_kind) == (rc.OTHER_FIELD, "ADDRESS")


@pytest.mark.parametrize(
    ("address", "parts"),
    [
        ("Strada Ortese, 99, 84031, Auletta, IT", ("Strada Ortese", "99")),
        ("G\u0142owackiego, 197A, 59-720, Tomasz\u00f3w Mazowiecki, Poland", ("G\u0142owackiego", "197A")),
        ("08626 Mosinee Hill", ("Mosinee Hill", "08626")),
        ("Ulitsa Zhubanova 45", ("Ulitsa Zhubanova", "45")),
        ("Hauptstrasse", ("Hauptstrasse", "")),
    ],
)
def test_address_parts_reads_both_profile_spellings(address, parts):
    assert rc.address_parts(address) == parts


def test_a_postal_profile_address_is_read_at_the_granularity_the_benchmark_annotates():
    postal = rs.parse_profile(
        "region:IT; address:Strada Ortese, 99, 84031, Auletta, IT; city:Auletta; postcode:84031; country:Italy"
    )
    # Nemotron-PII and SPY annotate the house number and the street, which is the head of the profile's address.
    assert rc.categorize("Strada Ortese, 99", "ADDRESS", [postal]) == rc.EXACT
    assert rc.categorize("99 Strada Ortese", "ADDRESS", [postal]) == rc.EXACT
    # Privasis-Zero and REDACT annotate the whole of it, pii-masking-300k the street alone.
    assert rc.categorize("Strada Ortese, 99, 84031, Auletta, IT", "ADDRESS", [postal]) == rc.EXACT
    assert rc.categorize("Strada Ortese", "STREET", [postal]) == rc.EXACT
    assert rc.categorize("Strada Ortesi, 99", "ADDRESS", [postal]) == rc.NEAR_COPY, "a copy the decoder got wrong"
    assert rc.categorize("Via Ricciotti, 109", "ADDRESS", [postal]) == rc.UNRELATED


def test_reports_have_no_other_document_comparison(tmp_path):
    result = _built()
    assert len(result.figure.axes) == len(result.benchmark_figure.axes) == 1
    assert not any('control' in column for column in result.summary.columns)
    assert 'control' not in result.frame.columns
    assert "Another document" not in result.latex
    paths = rc.write(result, tmp_path)
    assert paths and all('control' not in path.name for path in paths)


@pytest.mark.parametrize(("value", "expected"), [
    ("abcdefghiX", rc.NEAR_COPY),
    ("abcdefgXYZ", rc.NEAR_COPY),
    ("abcdefWXYZ", rc.UNRELATED),
])
def test_near_copy_threshold_is_thirty_percent(value, expected):
    assert rc.categorize(value, "PERSON_NAME", [{"given_name": "abcdefghij"}]) == expected


def test_near_copies_are_separate_from_from_profile_share():
    assert rc.FROM_PROFILE == {rc.EXACT, rc.REFORMATTED}
    assert rc.CATEGORIES[-1] == rc.UNRELATED


def test_merge_near_copies_folds_into_correct_or_other_field():
    assert rc.merge_category(rc.NEAR_COPY) == rc.REFORMATTED
    assert rc.merge_category(rc.OTHER_FIELD_NEAR_COPY) == rc.OTHER_FIELD
    assert rc.merge_category(rc.EXACT) == rc.EXACT
    rows = pd.DataFrame(
        {
            rs.BENCHMARK: ["spy_legal"] * 4,
            rs.LABEL: ["EMAIL"] * 4,
            rc.OWN: [rc.EXACT, rc.NEAR_COPY, rc.OTHER_FIELD_NEAR_COPY, rc.UNRELATED],
            rc.NO_FIELD: [False] * 4,
        }
    )
    merged = rc.merge_near_copy_labels(rows)
    assert list(merged[rc.OWN]) == [rc.EXACT, rc.REFORMATTED, rc.OTHER_FIELD, rc.UNRELATED]
    table = rc.share_table(merged, kinds=("EMAIL",), categories=rc.MERGED_CATEGORIES)
    assert rc.NEAR_COPY not in table.columns and rc.OTHER_FIELD_NEAR_COPY not in table.columns
    assert table.loc["EMAIL", rc.REFORMATTED] == pytest.approx(0.25)
    assert table.loc["EMAIL", rc.OTHER_FIELD] == pytest.approx(0.25)
    result = rc.build(
        *_spans_and_profiles(),
        scrubber="radar_lora_2x",
        kinds=("EMAIL", "PHONE", "ADDRESS"),
        benchmarks=BENCHMARKS,
        name="PII-RADAR",
        min_spans=1,
        merge_near_copies=True,
    )
    assert [column for column in rc.MERGED_CATEGORIES] == [
        column for column in result.own.columns if column in rc.MERGED_CATEGORIES
    ]
    assert rc.NEAR_COPY not in result.own.columns
    pd.testing.assert_series_equal(
        result.benchmark_kind.loc[rc.ALL_BENCHMARKS],
        result.own[rc.EXACT] + result.own[rc.REFORMATTED],
        check_names=False,
    )
    assert "near copies counted as correct" in result.heatmap.axes[0].get_title()
    assert rc.NEAR_COPY not in result.own.columns and rc.OTHER_FIELD_NEAR_COPY not in result.own.columns


@pytest.mark.parametrize(("value", "profile", "other_kind"), [
    ("+45 40 17 08 17", {"region": "DK", "phone_number": "40 17 08 17"}, "PHONE"),
    ("Karen.Holm@mail.dk", {"email": "karen.holm(at)mail[dot]dk"}, "EMAIL"),
    ("14 March 1971", {"date_of_birth": "03/14/1971"}, "DOB"),
    ("4532 7788 1290 4471", {"credit_card_number": "4532778812904471"}, "CREDIT_CARD"),
    ("Karen Holm", {"given_name": "Karen", "last_name": "Holm"}, "PERSON_NAME"),
])
def test_other_type_sweep_uses_candidate_format(value, profile, other_kind):
    result = rc.match_profile(value, "CITY", [profile])
    assert result.category == rc.OTHER_FIELD
    assert result.other_kind == other_kind
    assert result.other_distance == 0
    assert result.own_distance is None


@pytest.mark.parametrize(("value", "category", "distance"), [
    ("abcdefgXYZ", rc.OTHER_FIELD_NEAR_COPY, 0.3),
    ("abcdefWXYZ", rc.UNRELATED, 0.4),
])
def test_other_type_sweep_records_actual_distance_even_above_threshold(value, category, distance):
    result = rc.match_profile(value, "CITY", [{"given_name": "abcdefghij"}])
    assert result.category == category
    assert result.other_kind == "PERSON_NAME"
    assert result.other_value == "abcdefghij"
    assert result.other_distance == pytest.approx(distance)


def test_own_type_near_copy_takes_precedence_over_other_field():
    result = rc.match_profile("abcdefgXYZ", "CITY", [{"city": "abcdefghij", "given_name": "abcdefgXYZ"}])
    assert result.category == rc.NEAR_COPY
    assert result.own_distance == pytest.approx(0.3)
    assert result.other_distance is None, "fallback skipped when the intended type matches"


def test_sweep_excludes_metadata_and_does_not_approximate_dates_or_short_fields():
    assert rc.match_profile("en_US", "EMAIL", [{"locale": "en_US"}]).other_distance is None
    assert rc.categorize("1971-03-15", "CITY", [{"date_of_birth": "1971-03-14"}]) == rc.UNRELATED
    assert rc.categorize("54", "CITY", [{"age": "54"}]) == rc.UNRELATED


def test_span_export_and_examples_include_sweep_evidence(tmp_path):
    result = _built()
    evidence = {rc.OWN_DISTANCE, rc.OTHER_DISTANCE, rc.OTHER_KIND, rc.OTHER_VALUE}
    assert evidence <= set(rc.examples(result.frame).columns)
    paths = rc.write(result, tmp_path)
    spans = next(path for path in paths if path.name.endswith("_span_matches.csv"))
    assert evidence <= set(pd.read_csv(spans).columns)
    assert rc.OTHER_FIELD_NEAR_COPY in result.own.columns


@pytest.mark.parametrize("value", ["03/14/1971", "14 March 1971", "19710314", "1971-03-14T12:30:00"])
def test_cross_type_date_prefilter_preserves_common_formats(value):
    assert rc._could_be_date(value)


def test_sweep_does_not_date_parse_non_date_values(monkeypatch):
    profile = [{"date_of_birth": "1971-03-14"}]
    rc.match_profile("warm up", "CITY", profile)
    def unexpected_parse(*args, **kwargs):
        pytest.fail("non-date surrogate sent to expensive date parser")
    monkeypatch.setattr(rc.sc, "calendar_day", unexpected_parse)
    monkeypatch.setattr(rc.sc, "calendar_days", unexpected_parse)
    assert rc.categorize("someone@example.com", "CITY", profile) == rc.UNRELATED
    assert rc.categorize("4532 7788 1290 4471", "CITY", profile) == rc.UNRELATED


@pytest.mark.parametrize(("value", "profile", "kind"), [
    ("CALIFORNIA", {"state": "California"}, "STATE"),
    ("08/2028", {"card_expiry": "08/28"}, "CARD_EXPIRY"),
    ("2028-08", {"card_expiry": "08/28"}, "CARD_EXPIRY"),
])
def test_sweep_includes_profile_fields_without_target_kind(value, profile, kind):
    match = rc.match_profile(value, "CITY", [profile])
    assert match.category == rc.OTHER_FIELD
    assert match.other_kind == kind
    assert match.other_distance == 0


def test_parallel_frame_is_identical_to_serial_and_keeps_row_order(monkeypatch):
    spans, profiles = _spans_and_profiles()
    # Force several real process batches on the small fixture, including document boundaries.
    monkeypatch.setattr(rc, "MATCH_BATCH_SIZE", 5)
    serial = rc.conditioning_frame(spans, profiles, kinds=rc.PROFILE_KINDS)
    parallel = rc.conditioning_frame(spans, profiles, kinds=rc.PROFILE_KINDS, workers=2)
    pd.testing.assert_frame_equal(parallel, serial)


def test_disk_cache_skips_matching_and_invalidates_for_changed_inputs(tmp_path, monkeypatch):
    spans, profiles = _spans_and_profiles()
    kwargs = dict(kinds=rc.PROFILE_KINDS, workers=1, cache_dir=tmp_path)
    first = rc.cached_conditioning_frame(spans, profiles, **kwargs)
    original = rc.conditioning_frame
    def unexpected_recompute(*args, **kwargs):
        pytest.fail("cache hit recomputed span matching")
    monkeypatch.setattr(rc, "conditioning_frame", unexpected_recompute)
    pd.testing.assert_frame_equal(rc.cached_conditioning_frame(spans, profiles, **kwargs), first)
    monkeypatch.setattr(rc, "conditioning_frame", original)
    changed_spans = spans.copy()
    changed_spans.loc[0, rs.SURROGATE] = "something entirely different"
    changed = rc.cached_conditioning_frame(changed_spans, profiles, **kwargs)
    assert changed.loc[0, rc.OWN] != first.loc[0, rc.OWN]
    changed_profiles = profiles.copy()
    changed_profiles.loc[0, rs.PROFILES] = '["email:something entirely different"]'
    changed = rc.cached_conditioning_frame(changed_spans, changed_profiles, **kwargs)
    assert changed.loc[0, rc.OWN] == rc.EXACT
    assert len(list(tmp_path.glob("*.parquet"))) == 3


def test_disk_cache_key_tracks_rules_and_kind_selection(tmp_path, monkeypatch):
    spans, profiles = _spans_and_profiles()
    first = rc._frame_cache_path(spans, profiles, ("EMAIL",), tmp_path)
    assert rc._frame_cache_path(spans, profiles, ("PHONE",), tmp_path) != first
    monkeypatch.setattr(rc.sc, "REFERENCE_DATE", "changed reference date")
    assert rc._frame_cache_path(spans, profiles, ("EMAIL",), tmp_path) != first


def test_heatmap_pooled_margins_equal_exact_plus_reformatted_bar_segments():
    result = _built(kinds=("EMAIL", "PHONE", "ADDRESS"))
    pd.testing.assert_series_equal(
        result.benchmark_kind.loc[rc.ALL_BENCHMARKS],
        result.own[rc.EXACT] + result.own[rc.REFORMATTED],
        check_names=False,
    )
    pd.testing.assert_series_equal(
        result.benchmark_kind[rc.ALL_KINDS],
        result.benchmark_own[rc.EXACT] + result.benchmark_own[rc.REFORMATTED],
        check_names=False,
    )
    assert "excludes near copies" in result.heatmap.axes[0].get_title()
    assert "Exact + reformatted" in result.heatmap.axes[1].get_ylabel()
