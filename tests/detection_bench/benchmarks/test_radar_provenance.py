"""Where PII-RADAR's surrogates that are not from its profile come from."""

import json

import matplotlib

matplotlib.use("Agg")

import pandas as pd
import pytest

from src.detection_bench.benchmarks import radar_conditioning as rc
from src.detection_bench.benchmarks import radar_provenance as rp
from src.detection_bench.benchmarks import replaced_spans as rs
from src.detection_bench.common.plot_utils import setup_matplotlib

setup_matplotlib()

SCRUBBER = "pii_radar"


@pytest.mark.parametrize(
    ("surrogate", "gold", "kind", "profile", "expected"),
    [
        # PII-RADAR's decoder stopping at a token boundary.
        ("Joh", "Sayedi", "PERSON_NAME", {"given_name": "Ellen", "last_name": "Johansson"}, rp.PIECE_OF_VALUE),
        ("Källqv", "Garcia", "PERSON_NAME", {"given_name": "Monica", "last_name": "Källqvist"}, rp.PIECE_OF_VALUE),
        (
            "Vanessa Vanessa Iadanza",
            "Ioan-Ciprian",
            "PERSON_NAME",
            {"given_name": "Vanessa", "last_name": "Iadanza"},
            rp.REPEATED,
        ),
        ("Linköping, Linköping", "Gyeonggi", "CITY", {"city": "Linköping", "region": "SE"}, rp.REPEATED),
        (
            "Brøndbyvester, Central Jutland, Denmark",
            "Gyeonggi",
            "CITY",
            {"city": "Brøndbyvester", "state": "Central Jutland", "country": "Denmark"},
            rp.WITH_OTHER_FIELDS,
        ),
        (
            "127, Grzegórzki, PL",
            "Zvolen",
            "CITY",
            {"city": "Grzegórzki", "address": "Targowa, 127, 37-750, Grzegórzki, PL", "region": "PL"},
            rp.WITH_OTHER_FIELDS,
        ),
        # Part of the original survives next to the profile's value.
        ("Tomáš Impy", "Tomáš Dvořák", "PERSON_NAME", {"given_name": "Lisha", "last_name": "Impy"}, rp.WITH_ORIGINAL),
        (
            "Hamburg County",
            "Uintah County",
            "CITY",
            {"city": "Hamburg Bahrenfeld", "state": "Hamburg"},
            rp.WITH_ORIGINAL,
        ),
        (
            "4009340836114 5678",
            "5432 7890 1234 5678",
            "CREDIT_CARD",
            {"credit_card_number": "4009340003610956"},
            rp.WITH_ORIGINAL,
        ),
        ("PPSN: 55894532R", "PPSN: 12345678X", "NATIONAL_ID", {"national_id": "55894532R"}, rp.WITH_ORIGINAL),
        ("1. Januar 1955", "11. Januar 1955", "DOB", {"date_of_birth": "14.01.1989"}, rp.ORIGINAL_EDITED),
        ("Ev Stewart", "Dana Stewart", "PERSON_NAME", {"given_name": "Evan", "last_name": "Laube"}, rp.ORIGINAL_EDITED),
        # One CJK or Hangul character of the original is a syllable of the name.
        ("鈴", "鈴木健太", "PERSON_NAME", {"given_name": "Katarzyna", "last_name": "Kicińska"}, rp.ORIGINAL_EDITED),
        ("박", "박지영", "PERSON_NAME", {"given_name": "Sonia", "last_name": "Silvestri"}, rp.ORIGINAL_EDITED),
        ("V", "Vanessa", "PERSON_NAME", {"given_name": "Maguy", "last_name": "Dupont"}, rp.UNTRACED),
        # The profile's year, another day or month: dates have no near copies in the conditioning.
        ("06/06/1967", "03/01/1960", "DOB", {"date_of_birth": "09/06/1967"}, rp.GARBLED),
        ("14 juinui 1997", "12 juin 1962", "DOB", {"date_of_birth": "06/14/1997"}, rp.GARBLED),
        # A state written as its code in a slot a benchmark labels as a state, the ISO region in a passport slot.
        ("CL", "NH", "CITY", {"city": "Melilla", "state": "Castilla - Leon", "region": "ES"}, rp.OTHER_FIELD_PIECE),
        ("RU", "PA", "CITY", {"city": "Irkutsk", "region": "RU"}, rp.OTHER_FIELD_PIECE),
        ("IT", "DA", "PASSPORT", {"passport": "LA2895594", "region": "IT"}, rp.OTHER_FIELD_PIECE),
        (
            "33613 33613",
            "T2 34 AF6FZTO 3",
            "DRIVER_LICENSE",
            {"driver_license": "23650484S", "postcode": "33613"},
            rp.OTHER_FIELD_PIECE,
        ),
        ("Ononokie", "Stockholm", "CITY", {"city": "Ośno Lubuskie", "region": "PL"}, rp.UNTRACED),
        ("�", "李明", "PERSON_NAME", {"given_name": "Rosella", "last_name": "Swithenby"}, rp.UNTRACED),
        # A two-letter name is not read as a code: names take none.
        (
            "Ca",
            "Lee",
            "PERSON_NAME",
            {"given_name": "Ann", "last_name": "Holm", "state": "Castilla - Leon"},
            rp.UNTRACED,
        ),
    ],
)
def test_classify(surrogate, gold, kind, profile, expected):
    assert rp.classify(surrogate, gold, kind, [profile]) == expected


def test_a_profile_without_the_field_comes_first():
    profile = {"city": "Lima", "address": "57849 5th Street", "region": "PE"}
    assert rp.classify("57849", "31633", "ZIPCODE", [profile], no_field=True) == rp.NO_SUCH_FIELD
    assert rp.classify("8", "31633", "ZIPCODE", [profile], no_field=True) == rp.NO_SUCH_FIELD


def test_attribute_tiles_by_the_longest_piece_and_leaves_short_ones_out():
    assert rp.attribute("vanessavanessa", [("own", "vanessa")]) == {"own": 14}, "a value written twice counts twice"
    assert rp.attribute("abcxyz", [("own", "abc"), ("other", "abc")]) == {"own": 3}, "a tie goes to the earlier source"
    assert rp.attribute("ab", [("own", "ab")]) == {}, "two characters are no evidence"
    shares = rp.attribute("holmstewart", [("own", "holm"), ("original", "danastewart")])
    assert shares == {"own": 4, "original": 7}


@pytest.mark.parametrize(
    ("text", "value", "expected"),
    [
        ("cvl", "Centre-Val de Loire", True),
        ("lu", "Lublin", True),
        ("bfc", "Bourgogne-Franche-Comté", True),
        ("cb", "Cantabria", True),
        ("ru", "RU", True),
        ("xy", "Lublin", False),
        ("ub", "Lublin", False),
        ("lublin", "Lublin", False),
    ],
)
def test_is_code(text, value, expected):
    assert rp.is_code(text, value) is expected


@pytest.mark.parametrize(
    ("gold", "surrogate", "entries", "expected"),
    [
        ("Brian", "Bartie", [("Brian", "Bartie", None)], rp.EDIT_IS_SPAN),
        ("brian", "Bartie", [("Brian", "Bartie", None)], rp.EDIT_IS_SPAN),
        (
            "Gyeonggi",
            "Brøndbyvester, Central Jutland, Denmark",
            [("Gyeonggi, South Korea", "Brøndbyvester, Central Jutland, Denmark", None)],
            rp.EDIT_WIDER,
        ),
        ("Tomáš Dvořák", "Tomáš Impy", [("Dvořák", "Impy", None)], rp.EDIT_INSIDE),
        ("Knox County", "Bayanan", [], rp.NO_EDIT),
    ],
)
def test_edit_alignment(gold, surrogate, entries, expected):
    assert rp.edit_alignment(gold, surrogate, entries) == expected


@pytest.mark.parametrize(
    ("gold", "surrogate", "as_written", "folded"),
    [
        # PII-RADAR added a digit in front of an untouched card number, or junk behind a date.
        ("5234 7890 1234 5678", "35234 7890 1234 5678", True, True),
        ("1976-08-22T00:00:00", "1976-08-22T00:00:00WH00052", True, True),
        # The whole number, but no longer as written: a digit after the plus, a separator dropped, a capital lost.
        ("+358 50 123 4567", "+3358 50 123 4567", False, True),
        ("60611-0900", "606110900", False, True),
        ("Hennepin County", "Northennepin County", False, True),
        # Part of the original is not the original.
        ("Helga Breitner", "Sante Breitner", False, False),
        ("11. Januar 1955", "1. Januar 1955", False, False),
        # Shorter than a piece: a state code inside another one is chance.
        ("CA", "CAL", False, False),
        (None, "CAL", False, False),
    ],
)
def test_holds_whole_original(gold, surrogate, as_written, folded):
    assert rp.holds_whole_original(gold, surrogate) is as_written
    assert rp.holds_whole_original(gold, surrogate, folded=True) is folded


def test_whole_original_table_counts_the_red_spans_per_class():
    frame = pd.DataFrame(
        [
            (rc.UNRELATED, rp.ORIGINAL_EDITED, "5234 7890 1234 5678", "35234 7890 1234 5678"),
            (rc.UNRELATED, rp.ORIGINAL_EDITED, "+358 50 123 4567", "+3358 50 123 4567"),
            (rc.UNRELATED, rp.WITH_ORIGINAL, "Helga Breitner", "Sante Breitner"),
            # From the profile: not read, though it repeats the original.
            (rc.EXACT, None, "Anna Berg", "Anna Berg"),
        ],
        columns=[rc.OWN, rp.PROVENANCE, rs.GOLD, rs.SURROGATE],
    )
    table = rp.whole_original_table(frame)
    assert list(table.index) == [*(rp.CLASS_NAMES[name] for name in rp.CLASSES), rp.ALL_CLASSES_NAME]
    columns = [rp.SPANS, rp.WHOLE_ORIGINAL, rp.WHOLE_ORIGINAL_FOLDED]
    assert table.loc[rp.CLASS_NAMES[rp.ORIGINAL_EDITED], columns].tolist() == [2, 1, 2]
    assert table.loc[rp.CLASS_NAMES[rp.WITH_ORIGINAL], columns].tolist() == [1, 0, 0]
    assert table.loc[rp.ALL_CLASSES_NAME, columns].tolist() == [3, 1, 2]
    assert table.loc[rp.ALL_CLASSES_NAME, f"{rp.WHOLE_ORIGINAL}{rp.SHARE_SUFFIX}"] == pytest.approx(1 / 3)
    assert pd.isna(table.loc[rp.CLASS_NAMES[rp.GARBLED], f"{rp.WHOLE_ORIGINAL}{rp.SHARE_SUFFIX}"])


def test_names_and_colours_cover_the_classes_and_the_families():
    assert set(rp.CLASSES) == set(rp.CLASS_NAMES) == set(rp.FAMILY_BY_CLASS)
    assert set(rp.FAMILY_BY_CLASS.values()) == set(rp.FAMILIES) == set(rp.FAMILY_NAMES) == set(rp.FAMILY_COLORS)
    assert len(set(rp.FAMILY_COLORS.values())) == len(rp.FAMILIES)
    assert set(rp.EDITS) == set(rp.EDIT_NAMES)


# (benchmark, record id, profile, [(label, gold, surrogate, source label)], ledger pairs)
DOCUMENTS = (
    (
        "nemotron_test",
        0,
        (
            "region:SE; given_name:Linda; last_name:Andersson; email:linda.andersson@mail.se; city:Lerum; "
            "state:Västra Götaland"
        ),
        [("PERSON_NAME", "Wambui", "Anders", "first_name"), ("CITY", "Ohio", "VG", "state")],
        [("Wambui", "Anders"), ("Ohio", "VG")],
    ),
    (
        "nemotron_test",
        1,
        "region:DK; given_name:Karen; last_name:Holm; email:karen.holm@mail.dk; city:Aarhus; state:Midtjylland",
        [("PERSON_NAME", "Karl", "Karen", "first_name"), ("CITY", "Boston", "Aarhus", "city")],
        [("Karl", "Karen"), ("Boston", "Aarhus")],
    ),
    (
        "nemotron_test",
        2,
        "region:IT; given_name:Vanessa; last_name:Iadanza; email:vanessa.iadanza@mail.it; city:Roma; state:Lazio",
        [("PERSON_NAME", "Maria Rossi", "Maria Iadanza", "first_name")],
        [("Rossi", "Iadanza")],
    ),
    (
        "redact_full",
        0,
        "region:SE; given_name:Malin; last_name:Karlsson; email:malin.k@post.se; city:Malmö; state:Skåne",
        [
            ("PERSON_NAME", "Pedro Henrique", "Malin Malin Karlsson Karlsson", "Full_Name"),
            # Another document's e-mail address, in a city slot.
            ("CITY", "Lisboa", "vanessa.iadanza@mail.it", "City"),
        ],
        [("Pedro Henrique", "Malin Malin Karlsson Karlsson"), ("Lisboa", "vanessa.iadanza@mail.it")],
    ),
    (
        "redact_full",
        1,
        "region:BR; given_name:Bruno; last_name:Aparecida; email:bruno.a@mail.br; city:Recife; state:Pernambuco",
        # The first name takes the second one's original: another gold value of the same document.
        [("PERSON_NAME", "Ana", "Lucas", "First_Given_Name"), ("PERSON_NAME", "Lucas", "Bruno", "First_Given_Name")],
        [("Ana", "Lucas"), ("Lucas", "Bruno")],
    ),
)
BENCHMARKS = ("nemotron_test", "redact_full")


def _frames():
    spans, profiles, documents = [], [], []
    for benchmark, record_id, profile, rows, ledger in DOCUMENTS:
        sample_id = f"{benchmark}:{record_id}"
        keys = {rs.BENCHMARK: benchmark, rs.SCRUBBER: SCRUBBER, rs.RECORD_ID: record_id}
        profiles.append({**keys, rs.SAMPLE_ID: sample_id, rs.PROFILES: json.dumps([profile])})
        documents.append(
            {
                **keys,
                rp.LEDGER: json.dumps([{"original": original, "replacement": new} for original, new in ledger]),
                rp.GOLD_SPANS: json.dumps([[label, gold, source] for label, gold, _, source in rows]),
            }
        )
        for label, gold, surrogate, _ in rows:
            spans.append(
                {
                    **keys,
                    rs.SAMPLE_ID: sample_id,
                    rs.LANGUAGE: "en",
                    rs.REGION: None,
                    rs.LOCALE: None,
                    rs.IDENTITY: rs.parse_profile(profile)["region"],
                    rs.LABEL: label,
                    rs.GOLD: gold,
                    rs.OUTCOME: "regenerated",
                    rs.SURROGATE: surrogate,
                }
            )
    return pd.DataFrame(spans), pd.DataFrame(profiles), pd.DataFrame(documents)


@pytest.fixture(scope="module")
def provenance():
    spans, profiles, documents = _frames()
    conditioning = rc.build(
        spans,
        profiles,
        scrubber=SCRUBBER,
        kinds=("PERSON_NAME", "CITY"),
        benchmarks=BENCHMARKS,
        name="PII-RADAR",
        min_spans=1,
        merge_near_copies=True,
    )
    return rp.build(conditioning, profiles, documents, benchmarks=BENCHMARKS)


def test_build_classifies_every_span_not_from_the_profile(provenance):
    frame = provenance.frame
    red = frame[frame[rc.OWN] == rc.UNRELATED].set_index(rs.SURROGATE)
    assert red[rp.PROVENANCE].to_dict() == {
        "Anders": rp.PIECE_OF_VALUE,
        "VG": rp.OTHER_FIELD_PIECE,
        "Maria Iadanza": rp.WITH_ORIGINAL,
        "Malin Malin Karlsson Karlsson": rp.REPEATED,
        "vanessa.iadanza@mail.it": rp.UNTRACED,
        "Lucas": rp.UNTRACED,
    }
    assert frame.loc[frame[rc.OWN] != rc.UNRELATED, rp.PROVENANCE].isna().all(), "the rest is not classified"
    assert red.loc["VG", rp.SOURCE_LABEL] == "state" and red.loc["Maria Iadanza", rp.EDIT] == rp.EDIT_INSIDE


def test_the_family_shares_add_up_to_the_conditioning_red_segment(provenance):
    by_kind = provenance.by_kind
    assert by_kind.loc["PERSON_NAME", rp.RED_SPANS] == 4 and by_kind.loc["PERSON_NAME", rp.SPANS] == 6
    assert by_kind.loc["CITY", rp.RED_SHARE] == pytest.approx(2 / 3)
    assert by_kind[list(rp.CLASSES)].sum(axis=1).to_numpy() == pytest.approx(1.0), "a row splits its red spans"
    families = provenance.kind_families
    assert families.sum(axis=1).to_dict() == pytest.approx(by_kind[rp.RED_SHARE].to_dict())
    assert provenance.by_benchmark.loc[rc.ALL_BENCHMARKS, rp.RED_SPANS] == 6
    assert len(provenance.figure.axes[0].patches) == len(rp.FAMILIES) * len(families)


def test_excluded_kinds_leave_every_table_and_the_pooled_rows():
    spans, profiles, documents = _frames()
    conditioning = rc.build(
        spans,
        profiles,
        scrubber=SCRUBBER,
        kinds=("PERSON_NAME", "CITY"),
        benchmarks=BENCHMARKS,
        name="PII-RADAR",
        min_spans=1,
        merge_near_copies=True,
    )
    provenance = rp.build(conditioning, profiles, documents, benchmarks=BENCHMARKS, excluded_kinds=frozenset({"CITY"}))
    assert list(provenance.by_kind.index) == ["PERSON_NAME", rc.ALL_KINDS]
    assert set(provenance.frame[rs.LABEL]) == {"PERSON_NAME"}
    assert provenance.by_kind.loc[rc.ALL_KINDS, rp.RED_SPANS] == 4
    assert provenance.by_benchmark.loc[rc.ALL_BENCHMARKS, rp.RED_SPANS] == 4


def test_the_edit_table_compares_the_red_spans_with_the_rest(provenance):
    edits = provenance.edits
    inside = rp.EDIT_NAMES[rp.EDIT_INSIDE]
    assert edits.loc[inside, rp.RED_SHARE] == pytest.approx(1 / 6)
    assert edits.loc[rp.EDIT_NAMES[rp.EDIT_IS_SPAN], rp.REST] == pytest.approx(1.0)
    assert edits[f"{rp.RED_SHARE}_{rp.SPANS}"].sum() == 6 and edits[f"{rp.REST}_{rp.SPANS}"].sum() == 3


def test_source_labels_and_cross_checks(provenance):
    labels = provenance.source_labels
    assert labels.loc[("nemotron_test", "CITY", "state"), rp.RED_SHARE] == pytest.approx(1.0)
    checks = provenance.cross_checks
    assert checks.loc["CITY", rp.OTHER_DOCUMENT] == 1, "another document's e-mail address"
    assert checks.loc["PERSON_NAME", rp.SAME_DOCUMENT_GOLD] == 1, "another gold value of the same document"
    assert checks.loc[rc.ALL_KINDS, rp.RED_SPANS] == 6
    assert set(provenance.examples[rp.PROVENANCE]) <= set(rp.CLASS_NAMES.values())


def test_write_exports_the_tables_and_the_figures(provenance, tmp_path):
    paths = rp.write(provenance, tmp_path, stem="radar_provenance_test")
    assert {path.name for path in paths} >= {
        "radar_provenance_test_spans.csv",
        "radar_provenance_test_by_kind.csv",
        "radar_provenance_test_edits.csv",
        "radar_provenance_test_bars.png",
        "radar_provenance_test_benchmark_bars.pdf",
    }
    assert len(pd.read_csv(tmp_path / "radar_provenance_test_spans.csv")) == 6, "the red spans only"


def _scrubbed_file(directory):
    path = directory / "nemotron_test" / f"documents.{SCRUBBER}.jsonl"
    path.parent.mkdir(parents=True)
    records = [
        {
            "sample_id": "nemotron_test:a",
            "text": "Wambui lives in Ohio.",
            "spans": [
                {"start": 0, "end": 6, "label": "PERSON_NAME", "value": "Wambui", "source_label": "first_name"},
                {"start": 16, "end": 20, "label": "CITY", "value": "Ohio", "source_label": "state"},
            ],
            "scrubbed_text": "Anders lives in VG.",
            rp.RADAR_REPLACEMENTS_COLUMN: json.dumps([{"original": "Wambui", "replacement": "Anders"}]),
        },
        {"sample_id": "nemotron_test:b", "text": "Nothing here.", "spans": [], "scrubbed_text": "Nothing here."},
    ]
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    return path


def test_documents_are_read_once_and_cached(tmp_path, monkeypatch):
    path = _scrubbed_file(tmp_path)
    cache = tmp_path / "cache"
    documents = rp.load_documents([path], workers=1, cache_dir=cache)
    assert documents[rs.RECORD_ID].tolist() == [0, 1] and set(documents[rs.SCRUBBER]) == {SCRUBBER}
    assert json.loads(documents.loc[0, rp.GOLD_SPANS]) == [
        ["PERSON_NAME", "Wambui", "first_name"],
        ["CITY", "Ohio", "state"],
    ]
    assert rp.parse_ledger(documents.loc[0, rp.LEDGER]) == [("Wambui", "Anders", None)]
    assert pd.isna(documents.loc[1, rp.LEDGER]), "a record without a ledger"

    def refuse(*args, **kwargs):
        raise AssertionError("a fresh cache is not rebuilt")

    monkeypatch.setattr(rp, "ProcessPoolExecutor", refuse)
    assert rp.load_documents([path], workers=1, cache_dir=cache).equals(documents)
