"""File-name conventions of the scrubber variants."""

from src.detection_bench.common.scrubber_names import (
    RADAR_ABLATION_TAGS,
    RADAR_ABLATIONS,
    RADAR_CHECKPOINT_STEPS,
    RADAR_CHECKPOINT_TAGS,
    base_scrubber,
    is_anonymizer,
    is_faker_radar,
    is_rewrite_scrubber,
    presidio_threshold,
)


def test_presidio_variants_fold_onto_presidio_with_their_threshold():
    assert (
        base_scrubber("presidio_t07") == "presidio"
        and presidio_threshold("presidio_t07") == 0.7
    )
    assert (
        base_scrubber("presidio") == "presidio"
        and presidio_threshold("presidio") == 0.0
    )
    assert (
        base_scrubber("piiranha") == "piiranha"
        and presidio_threshold("piiranha") is None
    )


def test_rewrite_and_anonymizer_predicates():
    assert is_rewrite_scrubber("privasis_cleaner") and is_rewrite_scrubber(
        "anonymizer_4b"
    )
    assert not is_rewrite_scrubber("presidio_t07")
    assert is_rewrite_scrubber("openpipe_radar") and not is_rewrite_scrubber("openpipe")
    assert is_rewrite_scrubber("privasis_cleaner_replace")
    assert base_scrubber("privasis_cleaner_replace") == "privasis_cleaner_replace"
    assert is_rewrite_scrubber("privasis_cleaner_4b") and is_rewrite_scrubber("privasis_cleaner_4b_replace")
    assert is_rewrite_scrubber("radar") and base_scrubber("radar") == "radar"
    # `radar_redact` masks with `[MASKED_PII]`, so it is judged as a masker, not folded onto `radar`.
    assert not is_rewrite_scrubber("radar_redact") and base_scrubber("radar_redact") == "radar_redact"
    assert is_anonymizer("anonymizer_0_6b") and not is_anonymizer("openpipe")
    # The prompted LLMs mask; their `_replace` twins and ShinrAI rewrite.
    assert not is_rewrite_scrubber("gemma4_e4b") and is_rewrite_scrubber("gemma4_e4b_replace")
    assert not is_rewrite_scrubber("qwen38_27b") and is_rewrite_scrubber("qwen38_27b_replace")
    assert is_rewrite_scrubber("shinrai_pii") and not is_anonymizer("shinrai_pii")


def test_faker_variants_fold_onto_their_masker_and_read_as_rewriters():
    """`presidio_faker` is presidio's detections with Faker values in place of its masks."""
    assert is_faker_radar("presidio_faker") and not is_faker_radar("presidio")
    assert base_scrubber("presidio_faker") == "presidio"
    assert base_scrubber("scrubadub_faker") == "scrubadub"
    assert is_rewrite_scrubber("scrubadub_faker") and not is_rewrite_scrubber("scrubadub")


def test_radar_checkpoint_tags_are_one_rewriter_per_saved_step():
    """`radar_ckpts` saved every 781 steps and ended its epoch at step 20086: 26 checkpoints, 26 tags."""
    assert len(RADAR_CHECKPOINT_STEPS) == len(RADAR_CHECKPOINT_TAGS) == 26
    assert RADAR_CHECKPOINT_STEPS[:2] == (781, 1562) and RADAR_CHECKPOINT_STEPS[-2:] == (19525, 20086)
    assert list(RADAR_CHECKPOINT_STEPS) == sorted(set(RADAR_CHECKPOINT_STEPS))
    assert "radar_ckpts_7029" in RADAR_CHECKPOINT_TAGS
    assert all(is_rewrite_scrubber(tag) and base_scrubber(tag) == tag for tag in RADAR_CHECKPOINT_TAGS)
    assert all("." not in tag for tag in RADAR_CHECKPOINT_TAGS), "the tag is a file-name segment"


def test_radar_ablation_tags_are_one_gated_rewriter_per_ablation():
    """The 17 `abl_*` revisions of final_radar's recipe (10-09 to 11-09): one tag each, named after its revision."""
    assert len(RADAR_ABLATIONS) == len(set(RADAR_ABLATIONS)) == len(RADAR_ABLATION_TAGS) == 17
    assert RADAR_ABLATION_TAGS[0] == "radar_abl_causal" and "radar_abl_loss_copy0p1_edit0p5" in RADAR_ABLATION_TAGS
    assert all(tag.startswith("radar_") for tag in RADAR_ABLATION_TAGS), "copy-gate scoring keys off the prefix"
    assert all(is_rewrite_scrubber(tag) and base_scrubber(tag) == tag for tag in RADAR_ABLATION_TAGS)
    assert all("." not in tag for tag in RADAR_ABLATION_TAGS), "the tag is a file-name segment"
    assert not set(RADAR_ABLATION_TAGS) & set(RADAR_CHECKPOINT_TAGS)
