"""The AI4Privacy-300k template corpus: exact offsets, one slot per name, the
evaluation's own label map, and shards the template build reads unchanged."""

import json

import pyarrow.parquet as pq
import pytest

from src.edit_regen.data.commands import templatize_ai4privacy as command
from src.edit_regen.data.pii_masking import LABEL_TYPES
from src.edit_regen.data.templates.corpus import (
    ALL_LANGUAGES,
    iter_template_chunks,
    template_shards,
)


def _mask(text, *parts):
    """`(label, value)` pairs located left to right in `text`."""
    entries, cursor = [], 0
    for label, value in parts:
        start = text.index(value, cursor)
        entries.append({"value": value, "start": start, "end": start + len(value), "label": label})
        cursor = start + len(value)
    return entries


def _row(text, mask, *, id_="1A", language="English"):
    return {"id": id_, "language": language, "set": "train", "source_text": text,
            "privacy_mask": mask}


def _templatize(text, *parts, language="en", **kwargs):
    row = _row(text, _mask(text, *parts), **kwargs)
    return command.templatize_row(row, row_idx=0, language=language)


def test_the_label_map_is_the_evaluation_map_restricted_to_the_template_types():
    """What the model is trained to rewrite here is what it is scored on."""
    assert command.TYPE_BY_LABEL == {
        label: type_ for label, type_ in LABEL_TYPES.items() if type_ in command.TEMPLATE_TYPES
    }
    # SECADDRESS is the deliberate exception on both sides: copy, not `<ADDRESS>`.
    assert "SECADDRESS" not in command.TYPE_BY_LABEL


def test_placeholders_and_kept_values_sit_at_exact_output_offsets():
    text = "Email ada@example.test at 10:30 from 10.0.0.1, Flat 494."
    row = _templatize(text, ("EMAIL", "ada@example.test"), ("TIME", "10:30"),
                      ("IP", "10.0.0.1"), ("SECADDRESS", "Flat 494"))
    assert row["template"] == "Email <EMAIL> at 10:30 from 10.0.0.1, Flat 494."
    (email,) = row["spans"]
    assert row["template"][email["start"]:email["end"]] == "<EMAIL>"
    assert email == {"start": 6, "end": 13, "type": "EMAIL", "source_label": "EMAIL",
                     "value": "ada@example.test", "persona": 1}
    assert [(k["label"], row["template"][k["start"]:k["end"]]) for k in row["kept_pii"]] == [
        ("TIME", "10:30"), ("IP", "10.0.0.1"), ("SECADDRESS", "Flat 494")]
    assert row["n_masked"] == 1 and row["unlocated"] == [] and row["possible_leak"] is False
    assert row["source_id"] == "en:1A" and row["language"] == "en" and row["script"] == "Latn"


def test_adjacent_name_parts_fuse_into_one_slot_whatever_their_digits():
    row = _templatize("Applicant: Matjan Levik Yammine.", ("GIVENNAME1", "Matjan"),
                      ("GIVENNAME2", "Levik"), ("LASTNAME1", "Yammine"))
    assert row["template"] == "Applicant: <FULL_NAME>."
    assert [(s["type"], s["source_label"], s["value"]) for s in row["spans"]] == [
        ("FULL_NAME", "GIVENNAME1+GIVENNAME2+LASTNAME1", "Matjan Levik Yammine")]
    # One kind of part alone is one slot of that kind, not two of them.
    surnames = _templatize("Surnames: Balloi Eckrich", ("LASTNAME1", "Balloi"),
                           ("LASTNAME2", "Eckrich"))
    assert surnames["template"] == "Surnames: <SURNAME>"
    assert surnames["spans"][0]["source_label"] == "LASTNAME1+LASTNAME2"
    given = _templatize("Given: Ana Lu", ("GIVENNAME1", "Ana"), ("GIVENNAME2", "Lu"))
    assert given["template"] == "Given: <GIVEN_NAME>"
    # A lone middle name is a given name.
    assert _templatize("Middle: Lu", ("GIVENNAME2", "Lu"))["template"] == "Middle: <GIVEN_NAME>"


def test_a_line_break_or_another_span_between_name_parts_keeps_them_apart():
    broken = _templatize("Ana\nSmith", ("GIVENNAME1", "Ana"), ("LASTNAME1", "Smith"))
    assert broken["template"] == "<GIVEN_NAME>\n<SURNAME>"
    titled = _templatize("Ana Ms Smith", ("GIVENNAME1", "Ana"), ("TITLE", "Ms"),
                         ("LASTNAME1", "Smith"))
    assert titled["template"] == "<GIVEN_NAME> Ms <SURNAME>"
    assert [k["label"] for k in titled["kept_pii"]] == ["TITLE"]
    # No gap at all is not a whitespace gap.
    joined = _templatize("Smith-Jones", ("LASTNAME1", "Smith"), ("LASTNAME2", "Jones"))
    assert joined["template"] == "<SURNAME>-<SURNAME>"


def test_the_map_speaks_the_template_types_and_keeps_the_rest():
    text = "Born 12/03/1980, id 123, tel 555, at 5 High St, Leeds, LS1, UK; pass hunter2 @ 1.5,2.5"
    row = _templatize(text, ("BOD", "12/03/1980"), ("IDCARD", "123"), ("TEL", "555"),
                      ("BUILDING", "5"), ("STREET", "High St"), ("CITY", "Leeds"),
                      ("POSTCODE", "LS1"), ("COUNTRY", "UK"), ("PASS", "hunter2"),
                      ("GEOCOORD", "1.5,2.5"))
    assert row["template"] == ("Born <DOB>, id <NATIONAL_ID>, tel <PHONE>, at <ADDRESS_BUILDINGNUM> "
                               "<ADDRESS_STREET>, <ADDRESS_CITY>, <ADDRESS_ZIPCODE>, "
                               "<ADDRESS_COUNTRY>; pass hunter2 @ 1.5,2.5")
    assert [k["label"] for k in row["kept_pii"]] == ["PASS", "GEOCOORD"]


def test_rows_the_offsets_cannot_vouch_for_are_rejected_by_reason():
    text = "Email bob@example.test now"
    good = _mask(text, ("EMAIL", "bob@example.test"))
    mismatch = [{**good[0], "value": "not-the-span"}]
    assert command.templatize_row(_row(text, mismatch), row_idx=0, language="en") == "offset_mismatch"
    overlap = good + [{"value": "example.test", "start": 10, "end": 22, "label": "USERNAME"}]
    assert command.templatize_row(_row(text, overlap), row_idx=0, language="en") == "overlapping_spans"
    malformed = [{**good[0], "start": "6"}]
    assert command.templatize_row(_row(text, malformed), row_idx=0, language="en") == "malformed"
    assert command.templatize_row(_row(text, "EMAIL"), row_idx=0, language="en") == "malformed"
    assert command.templatize_row(_row("", []), row_idx=0, language="en") == "malformed"
    # A row of another language in a language's file is a corpus error, not a filter.
    assert command.templatize_row(_row(text, good, language="Dutch"), row_idx=0,
                                  language="en") == "language_mismatch"
    # An empty mask is a document with nothing to mask, and is written.
    empty = command.templatize_row(_row(text, []), row_idx=7, language="en")
    assert empty["template"] == text and empty["spans"] == [] and empty["row_idx"] == 7
    # A masking placeholder left in the text flags the row for the build to drop.
    leaked = _templatize("Dear [LASTNAME1_A], mail bob@example.test", ("EMAIL", "bob@example.test"))
    assert leaked["possible_leak"] is True


# --------------------------------------------------------------------------
# The written corpus
# --------------------------------------------------------------------------

ENGLISH = "data/train/1english_openpii_30k.jsonl"
DUTCH = "data/train/dutch_openpii_28k.jsonl"


def _write_corpus_files(directory):
    text = "Applicant: Matjan Levik Yammine, ada@example.test, IP 10.0.0.1, born 12/03/1980."
    english = [
        json.dumps(_row(text, _mask(text, ("GIVENNAME1", "Matjan"), ("GIVENNAME2", "Levik"),
                                    ("LASTNAME1", "Yammine"), ("EMAIL", "ada@example.test"),
                                    ("IP", "10.0.0.1"), ("BOD", "12/03/1980")), id_="1A")),
        json.dumps(_row("Email bob@example.test", [{"value": "wrong", "start": 6, "end": 22,
                                                     "label": "EMAIL"}], id_="2A")),
        "not json at all",
        json.dumps(_row("Nothing private here.", [], id_="3A")),
        json.dumps(_row("Dear [LASTNAME1_A], mail bob@example.test",
                        _mask("Dear [LASTNAME1_A], mail bob@example.test",
                              ("EMAIL", "bob@example.test")), id_="4A")),
    ]
    dutch_text = "Naam: Jan de Vries, geboren 03-12-1980"
    dutch = [json.dumps(_row(dutch_text, _mask(dutch_text, ("GIVENNAME1", "Jan"),
                                               ("LASTNAME1", "de Vries"), ("BOD", "03-12-1980")),
                             id_="1A", language="Dutch"))]
    paths = {ENGLISH: directory / "en.jsonl", DUTCH: directory / "nl.jsonl"}
    paths[ENGLISH].write_text("\n".join(english) + "\n\n", encoding="utf-8")
    paths[DUTCH].write_text("\n".join(dutch) + "\n", encoding="utf-8")
    return paths


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    paths = _write_corpus_files(tmp_path)
    monkeypatch.setattr(command, "TRAIN_FILES", ((ENGLISH, "en"), (DUTCH, "nl")))
    monkeypatch.setattr(command, "hf_hub_download",
                        lambda *, repo_id, filename, repo_type, revision, cache_dir: str(paths[filename]))
    return tmp_path / "templates"


def test_the_corpus_is_written_in_the_shard_schema_the_build_reads(corpus):
    manifest = command.build(output=corpus / "ai4privacy", limit_per_file=None)
    shards = template_shards(corpus, "ai4privacy")
    assert [path.name for path in shards] == ["part-00000-of-00002.parquet",
                                              "part-00001-of-00002.parquet"]
    table = pq.read_table(shards[0])
    assert table.schema.equals(command.arrow_schema())
    assert table.column_names == ["source", "source_id", "row_idx", "language", "script",
                                  "template", "spans", "kept_pii", "unlocated", "possible_leak",
                                  "n_masked"]
    rows = table.to_pylist() + pq.read_table(shards[1]).to_pylist()
    # Every line of the English file advances row_idx, rejected or not, so the
    # Dutch file's first row is the fifth document.
    assert [(row["source_id"], row["row_idx"]) for row in rows] == [
        ("en:1A", 0), ("en:3A", 3), ("en:4A", 4), ("nl:1A", 5)]
    assert {row["source"] for row in rows} == {"ai4privacy"}
    assert rows[0]["spans"][0] == {"start": 11, "end": 22, "type": "FULL_NAME",
                                   "source_label": "GIVENNAME1+GIVENNAME2+LASTNAME1",
                                   "value": "Matjan Levik Yammine", "persona": 1}
    ip_start = rows[0]["template"].index("10.0.0.1")
    assert rows[0]["kept_pii"] == [{"start": ip_start, "end": ip_start + 8, "label": "IP",
                                    "value": "10.0.0.1", "persona": 1}]
    assert [row["possible_leak"] for row in rows] == [False, False, True, False]
    assert rows[3]["template"] == "Naam: <FULL_NAME>, geboren <DOB>"

    assert manifest["n_rows"] == 4 and manifest["num_shards"] == 2
    assert manifest["reject_by_reason"] == {"malformed": 1, "offset_mismatch": 1}
    assert manifest["n_empty_mask"] == 1 and manifest["n_possible_leak"] == 1
    assert manifest["count_by_type"] == {"DOB": 2, "EMAIL": 2, "FULL_NAME": 2}
    assert manifest["kept_label_counts"] == {"IP": 1}
    assert [f["language"] for f in manifest["files"]] == ["en", "nl"]
    assert manifest["files"][0]["rows_read"] == 5 and manifest["files"][0]["rows_written"] == 3
    assert manifest["label_map"] == command.TYPE_BY_LABEL
    written = json.loads((corpus / "ai4privacy" / "manifest.json").read_text())
    assert written["n_rows"] == 4 and written["columns"] == table.column_names
    assert json.loads((corpus / "ai4privacy" / "build_args.json").read_text())["files"] == [
        ENGLISH, DUTCH]


def test_the_build_reads_the_corpus_like_any_other(corpus):
    """`iter_template_chunks` keeps the language asked for and drops flagged rows."""
    command.build(output=corpus / "ai4privacy")
    by_source = {"ai4privacy": template_shards(corpus, "ai4privacy")}
    dutch = [row for _, chunk in iter_template_chunks(by_source, language="nl", chunk_size=8,
                                                       limit=None) for row in chunk]
    assert [row["source_id"] for row in dutch] == ["nl:1A"]
    assert dutch[0]["source"] == "ai4privacy" and dutch[0]["_source_index"] == 3
    every = [row for _, chunk in iter_template_chunks(by_source, language=ALL_LANGUAGES,
                                                       chunk_size=8, limit=None) for row in chunk]
    # The leak row is gone; the empty-mask row stays for the build to skip.
    assert [row["source_id"] for row in every] == ["en:1A", "en:3A", "nl:1A"]


def test_a_smoke_build_caps_each_file_and_refuses_to_overwrite(corpus):
    manifest = command.build(output=corpus / "ai4privacy", limit_per_file=1)
    assert [f["rows_read"] for f in manifest["files"]] == [1, 1] and manifest["n_rows"] == 2
    with pytest.raises(FileExistsError):
        command.build(output=corpus / "ai4privacy", limit_per_file=1)
    assert command.build(output=corpus / "ai4privacy", limit_per_file=2, force=True)["n_rows"] == 2
