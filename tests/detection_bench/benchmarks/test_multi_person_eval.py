"""Person-aware replacement outcomes on documents naming several people."""

import json

import pandas as pd
import pytest

from src.detection_bench.benchmarks import multi_person_eval as mp
from src.detection_bench.benchmarks.radar import KEPT, REGENERATED

# Unknown to the registry, so `anchor_record` keeps the toy labels as written.
BENCHMARK = "toy"
NAME = "PERSON_NAME"

TEXT = (
    "Anna Kowalska (anna.k@mail.pl) met Piotr Nowak (piotr@nowak.pl). "
    "Anna signed; Nowak paid with card 4111 1111 1111 1111 and Anna with 5500 0000 0000 0004."
)
# Person 1 is rewritten towards line 1, person 2 towards line 2; lines 3 and 4 are pool draws.
LINES = [
    "region:PL; given_name:Ola; last_name:Zielinska; email:ola.z@poczta.pl; credit_card_number:4000000000000002",
    "region:DE; given_name:Jonas; last_name:Weber; email:jonas@weber.de; credit_card_number:5105105105105100",
    "region:DK; given_name:Mads; last_name:Jensen; email:mads@jensen.dk",
    "region:SE; given_name:Elsa; last_name:Berg; email:elsa@berg.se",
]


@pytest.fixture(autouse=True)
def toy_benchmark(monkeypatch):
    """The toy directory passes for a benchmark, so `collect` reads it."""
    monkeypatch.setattr(mp, "classify_benchmark_dir", lambda name: (name, name) if name == BENCHMARK else None)


def spans_of(text, *parts):
    """Gold spans for `(value, label, source_label)` parts, each found after the previous one."""
    spans, cursor = [], 0
    for value, label, source_label in parts:
        start = text.index(value, cursor)
        spans.append(
            {"start": start, "end": start + len(value), "label": label, "value": value, "source_label": source_label}
        )
        cursor = start + len(value)
    return spans


PARTS = [
    ("Anna Kowalska", NAME, "full_name"),
    ("anna.k@mail.pl", "EMAIL", "email"),
    ("Piotr Nowak", NAME, "full_name"),
    ("piotr@nowak.pl", "EMAIL", "email"),
    ("Anna", NAME, "first_name"),
    ("Nowak", NAME, "last_name"),
    ("4111 1111 1111 1111", "CREDIT_CARD", "card"),
    ("Anna", NAME, "first_name"),
    ("5500 0000 0000 0004", "CREDIT_CARD", "card"),
]


def rewrite(text, replacements):
    scrubbed = text
    for original, replacement in replacements.items():
        scrubbed = scrubbed.replace(original, replacement)
    return scrubbed


def record(replacements, lines=LINES):
    """A scrubbed record whose ledger and profile column read as PII-RADAR writes them."""
    return {
        "sample_id": "toy:1",
        "language": "pl",
        "text": TEXT,
        "spans": spans_of(TEXT, *PARTS),
        "ignore_spans": [],
        "scrubbed_text": rewrite(TEXT, replacements),
        "radar_replacements": json.dumps(
            [{"original": original, "replacement": replacement} for original, replacement in replacements.items()]
        ),
        "radar_profiles": json.dumps(["\n".join(lines)]),
    }


# Each person rewritten from its own line, in order.
PER_PERSON = {
    "Anna Kowalska": "Ola Zielinska",
    "anna.k@mail.pl": "ola.z@poczta.pl",
    "Piotr Nowak": "Jonas Weber",
    "piotr@nowak.pl": "jonas@weber.de",
    "Anna": "Ola",
    "Nowak": "Weber",
    "4111 1111 1111 1111": "5105 1051 0510 5100",
    "5500 0000 0000 0004": "4000 0000 0000 0002",
}
# Everyone folded onto line 1, as a one-profile PII-RADAR does.
FOLDED = {
    "Anna Kowalska": "Ola Zielinska",
    "anna.k@mail.pl": "ola.z@poczta.pl",
    "Piotr Nowak": "Ola Zielinska",
    "piotr@nowak.pl": "ola.z@poczta.pl",
    "Anna": "Ola",
    "Nowak": "Zielinska",
    "4111 1111 1111 1111": "4000 0000 0000 0002",
    "5500 0000 0000 0004": "4000 0000 0000 0002",
}


def write_scrubbed(tmp_path, rec):
    path = tmp_path / BENCHMARK / "documents.pii_radar_multipersonal.jsonl"
    path.parent.mkdir()
    path.write_text(json.dumps(rec) + "\n")
    return path


def test_person_index_numbers_people_by_first_mention():
    people = mp.person_index(spans_of(TEXT, *PARTS), TEXT)
    assert people.persons == 2
    assert people.person_of("Anna Kowalska") == 1 and people.person_of("Anna") == 1
    assert people.person_of("Piotr Nowak") == 2 and people.person_of("Nowak") == 2
    assert people.person_of("Mr.") is None, "a value with no name token belongs to nobody"


def test_person_index_pairs_single_parts_across_slots():
    text = "First: Anna. Last: Kowalska. First: Piotr. Last: Nowak."
    spans = spans_of(
        text, ("Anna", NAME, "first_name"), ("Kowalska", NAME, "last_name"), ("Piotr", NAME, "first_name"), ("Nowak", NAME, "last_name")
    )
    people = mp.person_index(spans, text)
    assert people.persons == 2
    assert people.person_of("Anna") == 1 and people.person_of("Kowalska") == 1
    assert people.person_of("Piotr") == 2 and people.person_of("Nowak") == 2


def test_profile_lines_reads_the_first_piece_line_by_line():
    lines = mp.profile_lines(record(PER_PERSON))
    assert [line["region"] for line in lines] == ["PL", "DE", "DK", "SE"]
    assert mp.profile_lines({"radar_profiles": None}) == [] and mp.profile_lines({}) == []


@pytest.mark.parametrize(
    ("surrogate", "label", "expected"),
    [
        ("Ola Zielinska", NAME, 1),
        ("Jonas Weber", NAME, 2),
        ("Weber", NAME, 2),
        ("jonas@weber.de", "EMAIL", 2),
        ("5105 1051 0510 5100", "CREDIT_CARD", 2),
        ("Nobody Known", NAME, mp.NO_LINE),
        ("whatever", "ORGANIZATION", mp.NO_LINE),
    ],
)
def test_attribute_line_names_the_line_the_surrogate_was_written_from(surrogate, label, expected):
    lines = [mp.rs.parse_profile(line) for line in LINES]
    line, _category = mp.attribute_line(surrogate, label, lines, language="pl")
    assert line == expected


def test_collect_reads_a_per_person_rewrite_as_two_people_on_two_lines(tmp_path):
    tables = mp.collect(write_scrubbed(tmp_path, record(PER_PERSON)))
    spans = tables.spans
    assert len(spans) == len(PARTS) and set(spans[mp.OUTCOME]) == {REGENERATED}
    by_value = spans.groupby(mp.VALUE)[mp.LINE].agg(set)
    assert by_value["Anna Kowalska"] == {1} and by_value["Anna"] == {1} and by_value["Piotr Nowak"] == {2}
    assert by_value["piotr@nowak.pl"] == {2} and by_value["5500 0000 0000 0004"] == {1}
    (doc,) = tables.documents.to_dict("records")
    assert doc[mp.PERSONS] == 2 and doc[mp.PERSONS_BEFORE] == 2 and doc[mp.PERSONS_AFTER] == 2 and doc[mp.LINES] == 4
    assert doc[mp.NAME_MENTIONS] == 5 and doc[mp.NAMES_ATTRIBUTED] == 5
    assert doc[mp.LINES_USED] == 2 and doc[mp.PERSONS_ATTRIBUTED] == 2
    assert doc[mp.PERSONS_ON_ONE_LINE] == 2 and doc[mp.PERSONS_IN_ORDER] == 2 and doc[mp.LINES_SHARED] == 0
    assert doc[f"{NAME}_before"] == 4 and doc[f"{NAME}_after"] == 4 and doc[f"{NAME}_collapsed"] is False
    assert doc["EMAIL_before"] == 2 and doc["EMAIL_after"] == 2 and doc["EMAIL_collapsed"] is False
    assert doc["CREDIT_CARD_collapsed"] is False


def test_collect_reads_a_folded_rewrite_as_collapse_and_a_shared_line(tmp_path):
    tables = mp.collect(write_scrubbed(tmp_path, record(FOLDED)))
    (doc,) = tables.documents.to_dict("records")
    assert doc[mp.PERSONS] == 2 and doc[mp.PERSONS_AFTER] == 1, "both people now read as Ola Zielinska"
    assert doc[mp.LINES_USED] == 1 and doc[mp.PERSONS_ATTRIBUTED] == 2
    assert doc[mp.PERSONS_ON_ONE_LINE] == 2, "each person is consistent with itself"
    assert doc[mp.PERSONS_IN_ORDER] == 1, "person 2 sits on line 1"
    assert doc[mp.LINES_SHARED] == 1
    assert doc["EMAIL_before"] == 2 and doc["EMAIL_after"] == 1 and doc["EMAIL_collapsed"] is True
    assert doc["CREDIT_CARD_collapsed"] is True
    assert doc[f"{NAME}_after"] < doc[f"{NAME}_before"] and doc[f"{NAME}_collapsed"] is True


def test_kept_values_count_as_themselves_and_single_values_are_not_judged(tmp_path):
    kept = {key: value for key, value in PER_PERSON.items() if "@" not in key}
    tables = mp.collect(write_scrubbed(tmp_path, record(kept)))
    emails = tables.spans[tables.spans[mp.LABEL].eq("EMAIL")]
    assert set(emails[mp.OUTCOME]) == {KEPT} and set(emails[mp.LINE]) == {mp.NO_LINE}
    (doc,) = tables.documents.to_dict("records")
    assert doc["EMAIL_before"] == 2 and doc["EMAIL_after"] == 2 and doc["EMAIL_collapsed"] is False
    assert doc["PHONE_before"] == 0 and doc["PHONE_collapsed"] is None, "a kind with one value or none is not judged"


def name_rows(spans, outcomes):
    return [
        {mp.LABEL: span["label"], mp.START: span["start"], mp.VALUE: span["value"], mp.OUTCOME: outcome,
         mp.SURROGATE: surrogate}
        for span, (outcome, surrogate) in zip(spans, outcomes)
    ]


def test_persons_before_after_reads_removed_and_non_name_surrogates_as_nobody():
    spans = spans_of(TEXT, *PARTS)
    rows = name_rows(spans, [
        (REGENERATED, "Ola Zielinska"), (REGENERATED, "x@y.z"), ("removed", None), (KEPT, None),
        (REGENERATED, "Ola"), (REGENERATED, "I"), (KEPT, None), (REGENERATED, "Ola"), (KEPT, None),
    ])
    assert mp.persons_before_after(spans, TEXT, rows) == (2, 1), "Piotr is removed and `I` names nobody"


def test_persons_before_after_leaves_ambiguous_and_unclean_gold_out_of_both_counts():
    text = "Katen Sok (Member #811) wrote to Piotr Nowak and Ola."
    spans = spans_of(text, ("Katen Sok (Member #811)", NAME, "full_name"), ("Piotr Nowak", NAME, "full_name"),
                     ("Ola", NAME, "full_name"))
    rows = name_rows(spans, [(REGENERATED, "Jan Kos"), ("ambiguous", None), (REGENERATED, "7 Ignaz Hell")])
    assert mp.persons_before_after(spans, text, rows) == (1, 1), "only Ola is judged; her glued surrogate is a name"


@pytest.mark.parametrize(
    ("surrogate", "expected"),
    [("7 Ignaz Hell", "Ignaz Hell"), ("Esme Esplin\nStarling Junction 4", "Esme Esplin"),
     ("Daisy Spearedspearebf@nba.com", "Daisy"), ("noxherd6f@usnews.com", ""), ("Maria Lis", "Maria Lis")],
)
def test_surrogate_name_keeps_the_name_part(surrogate, expected):
    assert mp.surrogate_name(surrogate) == expected


def test_persons_shares_and_crosstab():
    documents = pd.DataFrame(
        [
            {mp.BENCHMARK: "b", mp.SCRUBBER: "s", mp.PERSONS_BEFORE: 2, mp.PERSONS_AFTER: 1},
            {mp.BENCHMARK: "b", mp.SCRUBBER: "s", mp.PERSONS_BEFORE: 2, mp.PERSONS_AFTER: 2},
            {mp.BENCHMARK: "b", mp.SCRUBBER: "s", mp.PERSONS_BEFORE: 3, mp.PERSONS_AFTER: 4},
            {mp.BENCHMARK: "b", mp.SCRUBBER: "s", mp.PERSONS_BEFORE: 1, mp.PERSONS_AFTER: 1},
            {mp.BENCHMARK: "b", mp.SCRUBBER: "s", mp.PERSONS_BEFORE: 0, mp.PERSONS_AFTER: 0},
        ]
    )
    shares = mp.persons_shares(documents).set_index(mp.SUBSET)
    multi = shares.loc[mp.MULTI]
    assert multi["documents"] == 3 and multi["preserved"] == pytest.approx(1 / 3)
    assert multi["merged"] == pytest.approx(1 / 3) and multi["split"] == pytest.approx(1 / 3)
    assert multi["persons_ratio"] == pytest.approx((0.5 + 1 + 4 / 3) / 3)
    assert shares.loc[mp.SINGLE, "preserved"] == 1
    table = mp.persons_crosstab(documents, "s", cap=3)
    assert list(table.index) == ["1", "2", "3+"] and list(table.columns) == ["1", "2", "3+"]
    assert table.loc["2", "1"] == pytest.approx(0.5) and table.loc["3+", "3+"] == 1


def test_positions_restrict_the_rows_and_carry_the_persons_count(tmp_path):
    path = write_scrubbed(tmp_path, record(PER_PERSON))
    assert mp.collect(path, positions={5: 3}).documents.empty
    (doc,) = mp.collect(path, positions={0: 3}).documents.to_dict("records")
    assert doc[mp.PERSONS] == 3, "the persons frame's count is the reading"


def test_cache_round_trip_and_staleness(tmp_path):
    path = write_scrubbed(tmp_path, record(PER_PERSON))
    cache = tmp_path / "cache"
    assert not mp.is_cached(path, cache_dir=cache)
    tables = mp.load_many([path], cache_dir=cache)
    assert mp.is_cached(path, cache_dir=cache) and len(tables.spans) == len(PARTS)
    assert not mp.is_cached(path, positions={0: 2}, cache_dir=cache), "another row selection is another table"
    path.write_text(path.read_text() + "\n")
    assert not mp.is_cached(path, cache_dir=cache), "the source stamp moved"


def test_tables_aggregate_by_subset():
    documents = pd.DataFrame(
        [
            {mp.BENCHMARK: "b", mp.SCRUBBER: "s", mp.PERSONS: 2, "EMAIL_before": 2, "EMAIL_after": 1, "EMAIL_collapsed": True,
             mp.PERSONS_ATTRIBUTED: 2, mp.NAME_MENTIONS: 4, mp.NAMES_ATTRIBUTED: 4, mp.LINES_USED: 1,
             mp.PERSONS_ON_ONE_LINE: 2, mp.PERSONS_IN_ORDER: 1, mp.LINES_SHARED: 1},
            {mp.BENCHMARK: "b", mp.SCRUBBER: "s", mp.PERSONS: 2, "EMAIL_before": 2, "EMAIL_after": 2, "EMAIL_collapsed": False,
             mp.PERSONS_ATTRIBUTED: 2, mp.NAME_MENTIONS: 2, mp.NAMES_ATTRIBUTED: 1, mp.LINES_USED: 2,
             mp.PERSONS_ON_ONE_LINE: 2, mp.PERSONS_IN_ORDER: 2, mp.LINES_SHARED: 0},
            {mp.BENCHMARK: "b", mp.SCRUBBER: "s", mp.PERSONS: 1, "EMAIL_before": 1, "EMAIL_after": 1, "EMAIL_collapsed": None,
             mp.PERSONS_ATTRIBUTED: 1, mp.NAME_MENTIONS: 1, mp.NAMES_ATTRIBUTED: 1, mp.LINES_USED: 1,
             mp.PERSONS_ON_ONE_LINE: 1, mp.PERSONS_IN_ORDER: 1, mp.LINES_SHARED: 0},
        ]
    )
    for kind in mp.COLLAPSE_KINDS:
        if kind != "EMAIL":
            documents[f"{kind}_before"], documents[f"{kind}_after"], documents[f"{kind}_collapsed"] = 0, 0, None
    collapse = mp.collapse_shares(documents).set_index([mp.SUBSET, "kind"])
    assert collapse.loc[(mp.MULTI, "EMAIL"), "collapsed"] == pytest.approx(0.5)
    assert collapse.loc[(mp.MULTI, "EMAIL"), "distinct_ratio"] == pytest.approx(0.75)
    assert (mp.SINGLE, "EMAIL") not in collapse.index, "one value is nothing to collapse"
    (geometry,) = mp.geometry_shares(documents).to_dict("records")
    assert geometry["documents"] == 2 and geometry["names_attributed"] == pytest.approx(5 / 6)
    assert geometry["lines_used"] == pytest.approx(1.5)
    assert geometry["persons_in_order"] == pytest.approx(3 / 4) and geometry["documents_sharing_a_line"] == pytest.approx(0.5)
    spans = pd.DataFrame(
        [{mp.BENCHMARK: "b", mp.SCRUBBER: "s", mp.PERSONS: p, mp.OUTCOME: o} for p, o in [(2, KEPT), (2, REGENERATED), (1, KEPT)]]
    )
    shares = mp.outcome_shares(spans).set_index(mp.SUBSET)
    assert shares.loc[mp.MULTI, REGENERATED] == pytest.approx(0.5) and shares.loc[mp.SINGLE, KEPT] == pytest.approx(1.0)
