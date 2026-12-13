"""Cards and whole-document views of PII-RADAR's surrogates that are not from its profile."""

import json

import numpy as np
import pandas as pd
import pytest

from src.detection_bench.benchmarks import provenance_examples as ex
from src.detection_bench.benchmarks import radar_conditioning as rc
from src.detection_bench.benchmarks import radar_provenance as rp
from src.detection_bench.benchmarks import replaced_spans as rs

SCRUBBER = "pii_radar"
BENCHMARK = "nemotron_test"
PROFILE = "region:DK; given_name:Vanessa; last_name:Iadanza; city:Brøndbyvester; state:Central Jutland; country:Denmark"
TEXT = "Brian lives in Odense with Ana Lopez."
SCRUBBED = "Vanessa Vanessa Iadanza lives in Brøndbyvester, Central Jutland with Ana Iadanza."
# (label, gold, source label, surrogate, class, edit)
SPANS = (
    ("PERSON_NAME", "Brian", "first_name", "Vanessa Vanessa Iadanza", rp.REPEATED, rp.EDIT_IS_SPAN),
    ("CITY", "Odense", "city", "Brøndbyvester, Central Jutland", rp.WITH_OTHER_FIELDS, rp.EDIT_IS_SPAN),
    ("PERSON_NAME", "Ana Lopez", "first_name", "Ana Iadanza", rp.WITH_ORIGINAL, rp.EDIT_INSIDE),
)
LEDGER = (("Brian", "Vanessa Vanessa Iadanza"), ("Odense", "Brøndbyvester, Central Jutland"), ("Lopez", "Iadanza"))


def _record(text=TEXT, scrubbed=SCRUBBED, spans=SPANS, ledger=LEDGER, profile=PROFILE):
    return {
        "sample_id": f"{BENCHMARK}:0",
        "language": "en",
        "text": text,
        "spans": [
            {
                "start": text.index(gold),
                "end": text.index(gold) + len(gold),
                "label": label,
                "value": gold,
                "source_label": source,
            }
            for label, gold, source, *_ in spans
        ],
        "scrubbed_text": scrubbed,
        "radar_replacements": json.dumps([{"original": original, "replacement": new} for original, new in ledger]),
        "radar_profiles": json.dumps([profile]),
    }


def _red(record_id=0):
    return pd.DataFrame(
        [
            {
                rs.BENCHMARK: BENCHMARK,
                rs.SCRUBBER: SCRUBBER,
                rs.RECORD_ID: record_id,
                rs.LANGUAGE: "en",
                rs.LABEL: label,
                rs.GOLD: gold,
                rs.SURROGATE: surrogate,
                rc.OWN: rc.UNRELATED,
                rc.EXPECTED: "Vanessa | Iadanza" if label == "PERSON_NAME" else "Brøndbyvester",
                rc.OWN_DISTANCE: 0.35,
                rp.SOURCE_LABEL: source,
                rp.EDIT: edit,
                rp.PROVENANCE: provenance,
                rp.FAMILY: rp.FAMILY_BY_CLASS[provenance],
            }
            for label, gold, source, surrogate, provenance, edit in SPANS
        ]
    )


def test_read_records_numbers_them_as_the_span_tables_do(tmp_path):
    path = ex.scrubbed_path(BENCHMARK, SCRUBBER, scrubbed_dir=tmp_path)
    path.parent.mkdir(parents=True)
    lines = [json.dumps({"n": 0}), "", json.dumps({"n": 1}), "   ", json.dumps({"n": 2, "text": "Łódź ✓"})]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    records = ex.read_records([(BENCHMARK, 2), (BENCHMARK, 0)], scrubber=SCRUBBER, scrubbed_dir=tmp_path)
    assert records == {(BENCHMARK, 0): {"n": 0}, (BENCHMARK, 2): {"n": 2, "text": "Łódź ✓"}}, "blank lines skipped"


def test_read_span_table_keeps_the_text_as_written(tmp_path):
    path = tmp_path / "spans.csv"
    pd.DataFrame(
        {
            rs.BENCHMARK: [BENCHMARK, BENCHMARK],
            rs.RECORD_ID: [3, 4],
            rs.GOLD: ["NA", "None"],
            rs.SURROGATE: ["null", ""],
            rc.OWN_DISTANCE: [0.5, np.nan],
            rc.NO_FIELD: [True, False],
        }
    ).to_csv(path)
    frame = ex.read_span_table(path)
    assert frame[rs.GOLD].tolist() == ["NA", "None"]
    assert frame[rs.SURROGATE].tolist() == ["null", ""]
    assert frame[rs.RECORD_ID].tolist() == [3, 4]
    assert frame[rc.NO_FIELD].tolist() == [True, False]
    assert frame[rc.OWN_DISTANCE].iloc[0] == 0.5 and np.isnan(frame[rc.OWN_DISTANCE].iloc[1])
    assert ex.read_span_table(path, columns=[rs.RECORD_ID, rs.GOLD]).columns.tolist() == [rs.RECORD_ID, rs.GOLD]


def test_pick_takes_one_row_per_cell_in_turn_the_largest_cells_first():
    rows = pd.DataFrame({rs.BENCHMARK: ["b"] * 9, rs.LABEL: ["A"] * 5 + ["B"] * 3 + ["C"], "row": range(9)})
    picked = ex.pick(rows, n=4, seed=0)
    assert picked[rs.LABEL].tolist() == ["A", "B", "C", "A"]
    assert ex.pick(rows, n=4, seed=0).equals(picked), "the same seed draws the same rows"
    assert ex.pick(rows.iloc[:0], n=4).empty


@pytest.mark.parametrize(("label", "gold", "source", "surrogate", "provenance", "edit"), SPANS)
def test_locate_finds_the_gold_span_and_its_surrogate(label, gold, source, surrogate, provenance, edit):
    located = ex.locate(_record(), BENCHMARK, label, gold, surrogate)
    assert TEXT[located.start : located.end] == gold
    assert SCRUBBED[located.output[0] : located.output[1]] == surrogate
    ledger = {original: new for original, new in LEDGER}
    expected = "Lopez" if gold == "Ana Lopez" else gold
    assert [(original, new) for original, new, _ in located.entries] == [(expected, ledger[expected])]


def test_locate_falls_back_to_where_the_replacement_was_written():
    # Both anchors are gone (`Call ... now` was rewritten too), so only the surrogate itself locates the edit.
    spans = (("PERSON_NAME", "Brian", "first_name"),)
    record = _record(
        text="Call Brian now.", scrubbed="Phone Vanessa today.", spans=spans, ledger=(("Brian", "Vanessa"),)
    )
    located = ex.locate(record, BENCHMARK, "PERSON_NAME", "Brian", "Vanessa")
    assert record["scrubbed_text"][located.output[0] : located.output[1]] == "Vanessa"
    assert ex.locate(record, BENCHMARK, "PERSON_NAME", "Karl", "Vanessa") is None, "no such gold span"


def test_window_widens_to_whole_words():
    text = "alpha beta gamma delta epsilon"
    left, right = ex.window(text, text.index("gamma"), text.index("gamma") + 5, context=7)
    assert text[left:right] == "beta gamma delta"
    assert ex.window(text, 0, 5, context=100) == (0, len(text))


def test_marked_html_escapes_the_text_and_skips_overlapping_marks():
    text = "say <b>hi</b> now"
    shown = ex.marked_html(text, [ex.Mark(4, 13, "#0072B2", "a <tag>"), ex.Mark(7, 9, "#E69F00")], bounds=(4, 13))
    assert shown.startswith(ex.ELLIPSIS) and shown.endswith(ex.ELLIPSIS)
    assert "&lt;b&gt;hi&lt;/b&gt;" in shown and 'title="a &lt;tag&gt;"' in shown
    assert shown.count("<span") == 1, "the second mark overlaps the first"
    assert ex.EMPTY_MARK in ex.marked_html("ab", [ex.Mark(1, 1, "#0072B2")]), "an empty replacement still shows"


def test_explain_names_the_field_of_every_piece():
    profile = rs.parse_profile(PROFILE)
    pieces = rp.explain("Brøndbyvester, Central Jutland, Denmark", "Odense", "CITY", [profile])
    assert pieces == [
        rp.Piece(rp.normalized("Brøndbyvester"), rp.SOURCE_OWN, "city"),
        rp.Piece("centraljutland", rp.SOURCE_OTHER, "state"),
        rp.Piece("denmark", rp.SOURCE_OTHER, "country"),
    ]
    assert rp.explain("Vanessa Vanessa Iadanza", "Brian", "PERSON_NAME", [profile]) == [
        rp.Piece("vanessa", rp.SOURCE_OWN, "given_name"),
        rp.Piece("vanessaiadanza", rp.SOURCE_OWN, "full name"),
    ]
    assert rp.explain("Xq Lopez", "Ana Lopez", "PERSON_NAME", [profile]) == [
        rp.Piece("xq", None, None),
        rp.Piece("lopez", rp.SOURCE_ORIGINAL, None),
    ]


def test_tiling_keeps_the_boundary_between_two_copies():
    assert rp.tiling("vanessavanessa", [("own", "vanessa")]) == [(0, 7, "own"), (7, 14, "own")]


@pytest.mark.parametrize(
    ("surrogate", "kind", "profile", "expected"),
    [
        (
            "CL",
            "CITY",
            {"city": "Toledo", "state": "Castilla - Leon"},
            "a code of the profile's state (Castilla - Leon)",
        ),
        ("Jo", "PERSON_NAME", {"given_name": "Ellen", "last_name": "Johansson"}, "a piece of the profile's last_name"),
        ("ES", "CITY", {"city": "Toledo", "region": "ES"}, "part of the profile's region"),
        ("Ca", "PERSON_NAME", {"given_name": "Ellen", "state": "Castilla - Leon"}, None),
    ],
)
def test_short_reading(surrogate, kind, profile, expected):
    assert ex.short_reading(surrogate, "Garcia", kind, [profile]) == expected


def test_card_html_shows_both_texts_the_edit_the_pieces_and_the_profile():
    row = _red().iloc[2].to_dict()
    card = ex.card_html(row, _record())
    assert "Ana Lopez" in card and "Ana Iadanza" in card
    assert "Lopez</span> → <span" in card, "the ledger pair inside the span"
    assert rp.CLASS_NAMES[rp.WITH_ORIGINAL] in card and rp.EDIT_NAMES[rp.EDIT_INSIDE] in card
    assert "last_name" in card and "Central Jutland" in card
    assert "record not found" in ex.card_html(row, None)
    removal = _record(scrubbed=SCRUBBED.replace("Ana Iadanza", "Ana"), ledger=(*LEDGER[:2], ("Lopez", "")))
    assert f"Lopez</span> → {ex.EMPTY_MARK}" in ex.card_html({**row, rs.SURROGATE: "Ana"}, removal), "a removal"


def test_document_html_marks_every_span_in_both_texts():
    red = _red()
    matches = red[[rs.BENCHMARK, rs.RECORD_ID, rs.LABEL, rs.GOLD, rs.SURROGATE, rc.OWN]]
    rows = ex.document_rows(matches, red, (BENCHMARK, 0))
    assert rows[rp.PROVENANCE].tolist() == [provenance for *_, provenance, _ in SPANS]
    page = ex.document_html(_record(), BENCHMARK, rows)
    assert page.count('title="') == 2 * len(SPANS), "each span in the original and in the output"
    assert f"{rp.CLASS_NAMES[rp.REPEATED]} 1" in page and "3 not from the profile" in page


def test_busy_documents_prefer_many_classes_and_short_documents_fit():
    red = pd.concat([_red(0), _red(1).iloc[:1]], ignore_index=True)
    candidates = ex.busy_documents(red, benchmarks=[BENCHMARK], min_classes=2)
    assert candidates[rs.RECORD_ID].tolist() == [0]
    long_record = _record(text=TEXT * 100)
    records = {(BENCHMARK, 0): long_record, (BENCHMARK, 1): _record()}
    assert ex.short_documents(candidates, records) == [], "too long to show whole"
    everything = ex.busy_documents(red, benchmarks=[BENCHMARK], min_classes=1)
    assert ex.short_documents(everything, records) == [(BENCHMARK, 1)]


def test_summary_html_counts_the_selection():
    red = _red()
    summary = ex.summary_html(red, total=30)
    assert "<b>3</b> spans, 10.0 %" in summary and "Nemotron" in summary
    assert "No spans" in ex.summary_html(red.iloc[:0], total=30)


def test_a_card_without_a_class_shows_its_reading_and_verbatim_share():
    row = {**_red().iloc[2].to_dict(), rp.PROVENANCE: "", rc.OWN: rc.NEAR_COPY, ex.VERBATIM_SHARE: 0.9}
    card = ex.card_html(row, _record())
    assert rc.CATEGORY_NAMES[rc.NEAR_COPY] in card and "90 % of the original verbatim" in card
    assert rp.FAMILY_COLORS[rp.ORIGINAL_KEPT] in card, "coloured as part of the original kept"
