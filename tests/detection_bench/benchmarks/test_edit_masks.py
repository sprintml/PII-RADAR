"""Masked twins of rewriter outputs: every region of the source the rewriter edited becomes `[MASKED]`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from src.detection_bench.commands.mask_rewriter_edits import app, mask_file, masked_output
from src.detection_bench.benchmarks.edit_masks import (
    MASKED_SPANS_COLUMN,
    apply_masks,
    mask_record,
    mask_regions,
    masked_scrubber_name,
    word_pieces,
)
from src.detection_bench.common.scrubber_names import is_rewrite_scrubber


def masked(text: str, output: str, scrubber: str = "privasis_cleaner") -> dict[str, object]:
    record, _ = mask_record({"user_id": "u", "text": text, "scrubbed_text": output}, scrubber)
    return record


@pytest.mark.parametrize(
    "text,output,expected",
    [
        # A deleted name; the case-only change of the next word is no edit.
        ("Amber Maccallum entered the field.", "Entered the field.", "[MASKED] entered the field."),
        # A deleted phrase is one mask, the punctuation after it stays.
        (
            "paid the registration fee with 6504876475938248, and the clerk",
            "paid, and the clerk",
            "paid [MASKED], and the clerk",
        ),
        # The stories glue sentences without a space; the kept piece of the glued token is copied through.
        ("could cross.Jill Tucker arrived", "could cross. Arrived", "could cross.[MASKED] arrived"),
        # So is what the rewriter kept of an IP or of an e-mail.
        ("inspected 213.75.215.154, searching", "inspected 213.75, searching", "inspected 213.75.[MASKED], searching"),
        (
            "Send the key to ksenia789@belmedica.by, and",
            "Send the key to belmedica.by, and",
            "Send the key to [MASKED]@belmedica.by, and",
        ),
        # An abstraction masks the rewritten phrase once, without the stray letters the character diff matches.
        (
            "entered 832-339-3493 into the contact field, and paused",
            "entered a phone number, and paused",
            "entered [MASKED], and paused",
        ),
        # A line break separates two masks.
        ("Amber\nMaccallum left.", "Left.", "[MASKED]\n[MASKED] left."),
        # Inserted output text has no source position.
        ("He left.", "He quietly left.", "He left."),
        ("He left.", "He left.", "He left."),
    ],
)
def test_masks_the_edited_regions(text: str, output: str, expected: str) -> None:
    record = masked(text, output)
    assert record["scrubbed_text"] == expected
    assert apply_masks(text, [tuple(span) for span in record[MASKED_SPANS_COLUMN]]) == expected


def test_record_keeps_its_other_fields_and_the_spans_point_at_the_source() -> None:
    text = "Amber Maccallum paid with 6504876475938248 today."
    record, edits = mask_record(
        {"user_id": "nemotron_1", "template": "[NAME] paid", "text": text, "scrubbed_text": "Paid today."},
        "privasis_cleaner",
    )
    assert (record["user_id"], record["template"], record["text"]) == ("nemotron_1", "[NAME] paid", text)
    assert [text[a:b] for a, b in record[MASKED_SPANS_COLUMN]] == ["Amber Maccallum", "with 6504876475938248"]
    assert record["scrubbed_text"] == "[MASKED] paid [MASKED] today."
    assert edits.evidence == "estimated_alignment"


def test_word_pieces_split_at_punctuation_inside_a_token() -> None:
    text = "cross.Jill O'Neil 213.75"
    assert [text[a:b] for a, b in word_pieces(text)] == ["cross", "Jill", "O", "Neil", "213", "75"]


def test_regions_merge_across_punctuation_but_not_across_a_kept_piece() -> None:
    text = "Jill O'Neil and Bob"
    changed = {text.index("J"), text.index("N"), text.index("B")}
    # The unchanged `O` separates `Jill` from `Neil` and `and` separates `Neil` from `Bob`, so all three stay apart.
    assert [text[a:b] for a, b in mask_regions(text, changed)] == ["Jill", "Neil", "Bob"]
    changed |= {text.index("O")}
    assert [text[a:b] for a, b in mask_regions(text, changed)] == ["Jill O'Neil", "Bob"]


def test_apply_masks_rejects_overlapping_regions() -> None:
    with pytest.raises(ValueError, match="overlapping"):
        apply_masks("abcdef", [(0, 3), (2, 4)])


def test_masked_twin_reads_as_a_masker() -> None:
    assert masked_scrubber_name("privasis_cleaner_4b") == "privasis_cleaner_4b_masked"
    assert is_rewrite_scrubber("privasis_cleaner_4b")
    assert not is_rewrite_scrubber(masked_scrubber_name("privasis_cleaner_4b"))


def write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")


def test_mask_file_writes_the_twin_and_counts(tmp_path: Path) -> None:
    source = tmp_path / "nemotron_english.privasis_cleaner.jsonl"
    write_jsonl(source, [
        {"user_id": "a", "text": "Amber Maccallum entered.", "scrubbed_text": "Entered."},
        {"user_id": "b", "text": "Nothing here.", "scrubbed_text": "Nothing here."},
    ])
    destination = masked_output(source)
    assert destination == tmp_path / "nemotron_english.privasis_cleaner_masked.jsonl"
    summary = mask_file(source, destination)
    rows = [json.loads(line) for line in destination.read_text(encoding="utf-8").splitlines()]
    assert [row["scrubbed_text"] for row in rows] == ["[MASKED] entered.", "Nothing here."]
    assert [summary[key] for key in ("records", "masks", "unchanged_outputs", "masked_records")] == [2, 1, 1, 1]
    assert summary["masked_chars"] == len("Amber Maccallum")
    assert not list(tmp_path.glob("*.partial"))


def test_cli_refuses_a_masker_and_skips_an_existing_twin(tmp_path: Path) -> None:
    masker = tmp_path / "nemotron_english.presidio_t07.jsonl"
    write_jsonl(masker, [{"user_id": "a", "text": "Amber left.", "scrubbed_text": "[MASKED_PERSON] left."}])
    result = CliRunner().invoke(app, ["--input", str(masker)])
    assert result.exit_code != 0
    assert not masked_output(masker).exists()
    rewriter = tmp_path / "nemotron_english.privasis_cleaner.jsonl"
    write_jsonl(rewriter, [{"user_id": "a", "text": "Amber left.", "scrubbed_text": "Left."}])
    masked_output(rewriter).write_text("kept\n", encoding="utf-8")
    result = CliRunner().invoke(app, ["--input", str(rewriter)])
    assert result.exit_code == 0
    assert "exists" in result.output
    assert masked_output(rewriter).read_text(encoding="utf-8") == "kept\n"


@pytest.mark.parametrize('system', ['anonymizer_4b', 'privasis_cleaner'])
def test_saved_twin_replays_before_old_ledgers(system):
    from src.detection_bench.benchmarks.selection import reconstruct
    source = {'text': 'Contact John Smith today.', 'scrubbed_text': 'Contact James Smith today.'}
    if system.startswith('anonymizer'):
        source['anonymizer_replacements'] = [{'original': 'John Smith', 'replacement': 'James Smith'}]
    twin, _ = mask_record(source, system)
    direct = reconstruct(source, system, scoring_policy='mask_coverage')
    saved = reconstruct(twin, masked_scrubber_name(system), scoring_policy='mask_coverage')
    assert saved == direct
    assert saved.verified == system.startswith('anonymizer')
    assert twin['scrubbed_text'] == ('Contact [MASKED] today.' if saved.verified else 'Contact [MASKED] Smith today.')


@pytest.mark.parametrize('spans', [[[8, 500]], [[8, 12], [10, 18]], [[8.0, 18]], [[8, 12]]])
def test_saved_twin_rejects_invalid_or_mismatched_spans(spans):
    from src.detection_bench.benchmarks.selection import reconstruct
    with pytest.raises(ValueError):
        reconstruct({'text': 'Contact John Smith today.', 'scrubbed_text': 'Contact [MASKED] today.',
                     'masked_spans': spans}, 'privasis_cleaner_masked', scoring_policy='mask_coverage')


def test_legacy_twin_has_usable_spans_but_unknown_provenance():
    from src.detection_bench.benchmarks.selection import reconstruct
    result = reconstruct({'text': 'John', 'scrubbed_text': '[MASKED]', 'masked_spans': [[0, 4]]},
                         'anonymizer_4b_masked', scoring_policy='mask_coverage')
    assert result.intervals == ((0, 4),)
    assert not result.verified
    assert result.reason == 'missing_mask_provenance'


def test_anonymizer_masks_exact_operations_without_changing_retention_analysis():
    from src.detection_bench.benchmarks.rewriter_eval import reconstruct
    record = {'text': 'John Smith met John Smith.', 'scrubbed_text': 'James Smith met James Smith.',
              'anonymizer_replacements': [{'original': 'John Smith', 'replacement': 'James Smith'}]}
    twin, _ = mask_record(record, 'anonymizer_4b')
    assert twin['scrubbed_text'] == '[MASKED] met [MASKED].'
    assert twin['masked_spans'] == [[0, 10], [15, 25]]
    assert not set(range(5, 10)) & reconstruct(record, 'anonymizer_4b').positions


def test_cli_masks_shards_and_preserves_shard_number(tmp_path):
    source = tmp_path / 'mockaroo_world.privasis_cleaner.0-of-8.jsonl'
    write_jsonl(source, [{'text': 'Amber left.', 'scrubbed_text': 'Left.'}])
    destination = masked_output(source)
    assert destination.name == 'mockaroo_world.privasis_cleaner_masked.0-of-8.jsonl'
    destination.write_text('old output\n')
    result = CliRunner().invoke(app, ['--input', str(source), '--overwrite'])
    assert result.exit_code == 0, result.output
    row = json.loads(destination.read_text())
    assert row['scrubbed_text'] == '[MASKED] left.'
    assert row['mask_evidence'] == 'estimated_alignment'
