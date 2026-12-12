"""Multiperson documents: one profile per person and a fixed number of prefix profiles."""

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.edit_regen.data.templates import CachedTextProfileTemplateDataset
from src.edit_regen.data.templates.corpus import iter_template_chunks, template_shards
from tests.data.templates.builders import (
    person_twins,
    rows_by_document,
    span_text,
    template_rows,
    write_templates,
)


def _profile_ids(row, side):
    return row[f"{side}_profile_id"].split("|")


def test_the_manifest_counts_documents_by_person_and_pads_the_prefix_to_four(build_persons_cache):
    manifest = build_persons_cache().manifest
    assert manifest["prefix_profiles"] == 4
    assert manifest["split_counts"] == {"train": 4, "validation": 0}
    statistics = manifest["statistics"]["train"]
    assert (statistics["documents_persons_1"], statistics["documents_persons_2"],
            statistics["documents_persons_5plus"]) == (2, 1, 1)
    assert statistics["wrapped_documents"] == 1
    # Two one-person documents pad three positions each, the form two.
    assert statistics["distractor_profiles"] == 3 + 3 + 2
    assert statistics["persona_gaps"] == 0


@pytest.fixture(scope="module")
def persons_rows(build_persons_cache):
    dataset = CachedTextProfileTemplateDataset(cache_path=build_persons_cache().cache,
                                               split="train")
    assert dataset.prefix_profiles == 4
    return rows_by_document(dataset)


def test_every_prefix_holds_four_profiles_and_renders_values_one_to_one(persons_rows,
                                                                         qwen_regen_tokenizer):
    tokenizer = qwen_regen_tokenizer
    for row in persons_rows.values():
        prefix = tokenizer.decode(row["input_ids"][:row["profile_length"] - 1])
        assert prefix.count("\n") == 3
        assert row["input_ids"].index(tokenizer.eos_token_id) == row["profile_length"] - 1
        assert len(_profile_ids(row, "label")) == 4
        inputs = _profile_ids(row, "input")
        assert len(set(_profile_ids(row, "label") + inputs)) == 4 + len(inputs)
        # Within a document every rendered value maps one to one.
        forward, backward = {}, {}
        for item in row["char_spans"]:
            source, target = span_text(row, item, "source"), span_text(row, item, "target")
            assert forward.setdefault((item["pii_type"], source), target) == target
            assert backward.setdefault((item["pii_type"], target), source) == source


def test_each_person_of_a_document_reads_its_own_line_of_the_prefix(persons_rows,
                                                                     qwen_regen_tokenizer):
    form = persons_rows["openpii:0:openpii0"]
    lines = qwen_regen_tokenizer.decode(form["input_ids"][:form["profile_length"] - 1]).split("\n")
    names = [item for item in form["char_spans"] if item["pii_type"] == "name"]
    # The patient is the first line's person, the referee the second's.
    assert len(names) == 2
    for line, name in zip(lines, names):
        given, last = span_text(form, name, "target").split(" ", 1)
        assert f"given_name:{given}" in line and f"last_name:{last}" in line
    assert len(_profile_ids(form, "input")) == 2


def test_a_fifth_person_wraps_onto_the_first_profile_pair(persons_rows):
    five = persons_rows["openpii:6:openpii6"]
    targets = [span_text(five, item, "target") for item in five["char_spans"]
               if item["pii_type"] == "name"]
    assert len(set(targets[:4])) == 4 and targets[4] == targets[0]
    assert len(_profile_ids(five, "input")) == 4


def test_a_one_person_document_has_one_input_profile(persons_rows):
    assert len(_profile_ids(persons_rows["openpii:1:openpii1"], "input")) == 1


def test_a_multiperson_twin_must_be_a_row_of_its_template_shard(tmp_path):
    templates_root, persons_root = tmp_path / "templates", tmp_path / "persons"
    write_templates(templates_root, "openpii", template_rows())
    (persons_root / "openpii" / "parquet").mkdir(parents=True)
    twin = person_twins()[0]
    path = persons_root / "openpii" / "parquet" / "part-00000.parquet"
    pq.write_table(pa.Table.from_pylist([twin]), path)
    shards = {"openpii": template_shards(templates_root, "openpii")}

    def read():
        return [row for _, chunk in iter_template_chunks(
            shards, language="en", chunk_size=8, limit=None, persons_root=persons_root)
            for row in chunk]

    rows = read()
    assert [row["persons"] for row in rows] == [2, 1, 1, 1]
    assert rows[0]["spans"][-1]["persona"] == 2

    pq.write_table(pa.Table.from_pylist([dict(twin, template=twin["template"] + "!")]), path)
    with pytest.raises(ValueError, match="template differs"):
        read()
    pq.write_table(pa.Table.from_pylist([dict(twin, row_idx=99)]), path)
    with pytest.raises(ValueError, match="does not"):
        read()
