"""Reading a built cache back: row layout, profile prefix, ablation cut, generation checks."""

import json
import shutil
from types import SimpleNamespace

import pytest

from src.edit_regen.data.factory import DataMode, build_data_bundle
from src.edit_regen.data.templates import (
    PREVIOUS_TEMPLATE_ALGORITHM,
    TEMPLATE_ALGORITHM,
    CachedTextProfileTemplateDataset,
)
from tests.data.templates.builders import row_by_document, rows_by_document, splice_edits


def test_the_rows_are_edit_pairs_behind_a_masked_profile_prefix(default_build,
                                                                  qwen_regen_tokenizer):
    tokenizer = qwen_regen_tokenizer
    dataset = CachedTextProfileTemplateDataset(cache_path=default_build.cache, split="train",
                                               tokenizer=tokenizer)
    assert dataset.carries_edit_spans and dataset.profile_prefix
    assert len(dataset) == 3
    by_document = rows_by_document(dataset)

    form = by_document["openpii:0:openpii0"]
    assert form["user_id"] != form["label_user_id"]
    assert {span["pii_type"] for span in form["char_spans"]} == {
        "name", "date_of_birth", "street", "building_number", "city", "postcode",
        "state", "email", "age", "sex"}
    # Both names are edits: this build tells no personas apart.
    assert "Referee: Bob Roy" not in form["source_text"]
    for row in by_document.values():
        # The profile prefix is masked out of the labels and closed by one EOS.
        assert row["labels"][:row["profile_length"]] == [-100] * row["profile_length"]
        assert row["input_ids"][row["profile_length"] - 1] == tokenizer.eos_token_id
        assert row["input_ids"].index(tokenizer.eos_token_id) == row["profile_length"] - 1
        document = row["input_ids"][row["profile_length"]:]
        assert splice_edits(document, row["edit_spans"]) == row["target_input_ids"]


def test_the_profile_prefix_states_the_whole_address_the_document_cuts_from(
        default_build, qwen_regen_tokenizer):
    dataset = CachedTextProfileTemplateDataset(cache_path=default_build.cache, split="train")
    row = row_by_document(dataset, "openpii:0:openpii0")
    prefix = qwen_regen_tokenizer.decode(row["input_ids"][:row["profile_length"] - 1])
    # `address:<street>, <number>, <postcode>, <city>, <country>` -- the pool's
    # own five parts, restated city and country included.
    address = prefix.split("address:")[1].split(";")[0]
    assert address.count(",") == 4


def test_a_cache_records_its_mixture_and_a_run_naming_another_one_is_refused(default_build):
    """Its benchmarks would score a taxonomy this cache never trained."""
    assert default_build.manifest["mixture"] == "v7"
    CachedTextProfileTemplateDataset(args=SimpleNamespace(mixture="v7"),
                                     cache_path=default_build.cache, split="train")
    with pytest.raises(RuntimeError, match="data.mixture='other'"):
        CachedTextProfileTemplateDataset(args=SimpleNamespace(mixture="other"),
                                         cache_path=default_build.cache, split="train")


def test_the_reader_refuses_every_other_generation(default_build, tmp_path):
    cache = tmp_path / "cache"
    shutil.copytree(default_build.cache, cache)
    recorded = json.loads((cache / "manifest.json").read_text())

    def with_algorithm(algorithm):
        (cache / "manifest.json").write_text(json.dumps({**recorded, "algorithm": algorithm}))
        return CachedTextProfileTemplateDataset(cache_path=cache, split="train")

    for algorithm in ("template-profile-text-prefix-v3", "template-profile-independent-spans-v6",
                      "template-profile-per-persona-v7", "natural-profile-independent-spans-v2"):
        with pytest.raises(RuntimeError, match="algorithm"):
            with_algorithm(algorithm)
    assert len(with_algorithm(TEMPLATE_ALGORITHM)) == 3
    # The mixture before the postal forms were widened shares this row layout
    # exactly, so it stays loadable as the control a comparison needs.
    assert len(with_algorithm(PREVIOUS_TEMPLATE_ALGORITHM)) == 3


def test_the_reader_can_cut_the_profile_prefix_for_the_unconditioned_ablation(default_build):
    """The same rows from the document on; only a model without the prefix reads them."""
    cache = default_build.cache
    with_prefix = CachedTextProfileTemplateDataset(cache_path=cache, split="train")
    without = CachedTextProfileTemplateDataset(cache_path=cache, split="train",
                                               profile_prefix=False)
    assert with_prefix.profile_prefix and not without.profile_prefix
    assert len(without) == len(with_prefix) == 3
    for index in range(len(without)):
        row, cut = with_prefix[index], without[index]
        start = row["profile_length"]
        assert cut["input_ids"] == row["input_ids"][start:]
        assert cut["labels"] == row["labels"][start:] and -100 not in cut["labels"]
        assert cut["length"] == len(cut["input_ids"]) == without.sequence_lengths[index]
        assert cut["profile_length"] == 0
        # Spans were in document coordinates all along, so they still splice.
        assert cut["edit_spans"] == row["edit_spans"]
        assert splice_edits(cut["input_ids"], cut["edit_spans"]) == cut["target_input_ids"]


def test_a_data_bundle_accepts_a_prefixless_cache_only_for_a_prefixless_model(
        default_build, qwen_regen_tokenizer):
    catalog = {"cut": {"_target_": "src.edit_regen.data.templates.CachedTextProfileTemplateDataset",
                       "cache_path": str(default_build.cache), "split": "train",
                       "profile_prefix": False}}

    def bundle(profile_prefix):
        return build_data_bundle(SimpleNamespace(tasks=["cut"]), qwen_regen_tokenizer,
                                 mode=DataMode.PROFILE_CONDITIONED_REGEN, catalog=catalog,
                                 upsample_factor=10, profile_prefix=profile_prefix)

    assert len(bundle(False).dataset) == 3
    with pytest.raises(ValueError, match="does not carry"):
        bundle(True)
