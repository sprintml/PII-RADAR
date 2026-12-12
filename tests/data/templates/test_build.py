"""Building a miniature template-profile cache from the fixture corpus, end to end."""



from src.edit_regen.data.templates import (
    ALL_LANGUAGES,
    TEMPLATE_ALGORITHM,
    CachedTextProfileTemplateDataset,
)
from src.edit_regen.data.templates.dates import date_formats, render_date
from src.edit_regen.data.templates.insertion import IP_PLACEHOLDER
from tests.data.templates.builders import row_by_document, rows_by_document, span_text


def test_a_default_build_writes_the_documents_that_carry_mapped_pii(default_build):
    manifest = default_build.manifest
    assert manifest["split_counts"] == {"train": 3, "validation": 0}
    assert manifest["skipped"] == {"no_mapped_pii": 1}
    assert manifest["upsample_factor"] == 10
    assert 1 <= manifest["max_required_upsample_factor"] <= 10
    assert manifest["filled"]["unmapped_TIME"] == 1
    assert manifest["statistics"]["train"]["max_source_tokens"] > 2500
    assert manifest["algorithm"] == TEMPLATE_ALGORITHM


def test_a_document_writes_one_date_layout_on_both_sides_of_the_pair(default_build):
    statistics = default_build.manifest["statistics"]["train"]
    assert statistics["date_slots"] == 1
    assert sum(value for key, value in statistics.items()
               if key.startswith("date_format_") and key != "date_format_fallback") == 1

    dataset = CachedTextProfileTemplateDataset(cache_path=default_build.cache, split="train")
    row = row_by_document(dataset, "openpii:0:openpii0")
    date = next(item for item in row["char_spans"] if item["pii_type"] == "date_of_birth")
    source, target = span_text(row, date, "source"), span_text(row, date, "target")
    # The pool writes every fixture date as `1980-01-NN`, so both sides differ
    # only in the day, and the one layout the document drew is the one layout
    # that reproduces each of them from its own day.
    assert source != target
    shared = [layout for layout in date_formats("en")
              if any(render_date(day, 1, 1980, layout, language="en") == source
                     for day in range(1, 29))
              and any(render_date(day, 1, 1980, layout, language="en") == target
                      for day in range(1, 29))]
    assert shared, (source, target)


def test_states_are_shortened_in_a_share_of_documents_and_counted(build_cache):
    statistics = build_cache(renders_per_document=24).manifest["statistics"]["train"]
    assert statistics["state_slots"] >= 24
    # 40% of documents shorten; over 24 renders of the one stateful template
    # both outcomes have to show up, and neither may exceed the total.
    assert 0 < statistics["state_shortened"] < statistics["state_slots"]


def test_all_languages_renders_every_language_the_shards_carry(build_cache):
    """`language=all` keeps the non-English rows the default build filters out."""
    built = build_cache(language=ALL_LANGUAGES)
    manifest = built.manifest
    assert manifest["split_counts"] == {"train": 4, "validation": 0}
    assert manifest["templates"]["language"] == ALL_LANGUAGES
    statistics = manifest["statistics"]["train"]
    assert statistics["documents_language_en"] == 3
    assert statistics["documents_language_fr"] == 1
    # The manifest records the inventory of every language it actually wrote.
    assert set(manifest["templates"]["date_formats"]["by_language"]) == {"en", "fr"}

    dataset = CachedTextProfileTemplateDataset(cache_path=built.cache, split="train")
    french = row_by_document(dataset, "openpii:4:openpii4")
    assert french["source_text"].startswith("Nom: ") and french["edit_spans"]


def test_renders_per_document_pairs_each_template_with_fresh_profiles(build_cache):
    once = build_cache(language=ALL_LANGUAGES)
    four = build_cache(language=ALL_LANGUAGES, renders_per_document=4)
    assert four.manifest["split_counts"] == {split: 4 * count for split, count
                                             in once.manifest["split_counts"].items()}
    assert four.manifest["templates"]["renders_per_document"] == 4

    rows = rows_by_document(CachedTextProfileTemplateDataset(cache_path=four.cache, split="train"))
    single = rows_by_document(CachedTextProfileTemplateDataset(cache_path=once.cache, split="train"))
    for document_id, row in single.items():
        # The first render is the single-render build, seed for seed.
        assert rows[document_id]["label_profile_id"] == row["label_profile_id"]
        assert rows[document_id]["target_text"] == row["target_text"]
        renders = [rows[f"{document_id}#{replica}"] for replica in range(1, 4)]
        assert len({render["label_profile_id"] for render in renders} |
                   {row["label_profile_id"]}) == 4


def test_a_sampled_ip_build_renders_the_draw_with_one_ip_edit_per_document(build_cache):
    built = build_cache(language=ALL_LANGUAGES, insert_ip=True, sample_documents=3)
    manifest = built.manifest
    sample = manifest["templates"]["sample_documents"]
    # Six rows, one flagged as a leak: five eligible, three drawn, and a drawn
    # row with no mapped PII is skipped rather than replaced.
    assert (sample["count"], sample["eligible"]) == (3, 5)
    assert "no label" in manifest["templates"]["ip_insertion"]["policy"]
    written = manifest["split_counts"]["train"]
    skipped = manifest["skipped"]
    assert written == 3 - skipped.get("no_mapped_pii", 0) - skipped.get("no_ip_position", 0)
    statistics = manifest["statistics"].get("train", {})
    assert statistics.get("ip_inserted", 0) == written
    dataset = CachedTextProfileTemplateDataset(cache_path=built.cache, split="train")
    for index in range(len(dataset)):
        row = dataset[index]
        assert row["document_id"].endswith("+ip")
        assert [item["pii_type"] for item in row["char_spans"]].count("ip_address") == 1
        assert IP_PLACEHOLDER not in row["source_text"] + row["target_text"]
        # Span-level detection scoring reads one span per PII, and those spans
        # cover exactly the tokens `pii_positions` flattens.
        assert row["pii_spans"]["ip_address"]
        assert {pii_type: sorted({p for item in spans for p in item})
                for pii_type, spans in row["pii_spans"].items()} == {
            pii_type: sorted(set(positions))
            for pii_type, positions in row["pii_positions"].items()}


def test_without_the_insertion_the_same_build_writes_no_ip_edit(build_cache):
    plain = build_cache(language=ALL_LANGUAGES).manifest
    assert plain["templates"]["ip_insertion"] is None
    assert "field_ip_address" not in plain["statistics"]["train"]


def test_the_position_cap_drops_documents_that_are_too_long(build_cache):
    capped = build_cache(max_document_tokens=256).manifest
    assert capped["skipped"]["document_too_long"] >= 1


def test_the_frame_budget_drops_replacements_that_are_too_long(build_cache):
    narrow = build_cache(upsample_factor=1, max_document_tokens=0).manifest
    assert narrow["skipped"]["replacement_too_long"] >= 1
