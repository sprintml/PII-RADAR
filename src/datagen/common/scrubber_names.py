"""Scrubber tags and the one question asked of them here: does the scrubber rewrite text instead of masking it?"""

from __future__ import annotations

# Scrubbers that rewrite prose instead of emitting `[MASKED_*]` tokens; their masks never align. `*_replace` tags are
# a tool under `--mode replace` (surrogate values instead of deletions); each PII-RADAR export, checkpoint and
# quantization gets its own tag so outputs and eval caches never overwrite each other. `radar_redact` (gate-only
# export under `--mode redact`) writes `[MASKED_PII]` and no ledger, so it stays a masker.
# `radar_ckpts_<step>` are the 26 checkpoints of the `radar_ckpts` revision (saved every 781 steps, the epoch ending
# at 20086) and `radar_abl_<variant>` the ablations of the final_radar recipe, all stopped at step 7810. Both are a
# training curve / ablation study rather than systems, so they stay out of `plot_utils.FANCY_NAMES`.
REWRITE_SCRUBBERS = frozenset(
    {
        "privasis_cleaner", "privasis_cleaner_4b", "privasis_cleaner_4b_replace", "privasis_cleaner_replace",
        "anonymizer_0_6b", "anonymizer_1_7b", "anonymizer_4b", "openpipe_radar",
        "radar", "radar_cosine", "radar_text", "radar_text_eq_fft", "radar_lora64", "radar_lora_eq", "radar_lora_full",
        "radar_lora_2x", "radar_lora8", "radar_lora8_2x", "radar_lora8_10x", "radar_ip_gurom", "radar_final",
        # pii_radar sampling from Faker / field-mixed profile pools, and with packed batches.
        "pii_radar", "pii_radar_fakerpool", "pii_radar_mixedpool", "pii_radar_packed",
        # Four target profiles in the prefix: `radar_profiles` holds the four lines joined by newlines.
        "pii_radar_multipersonal",
        # The frozen decoder quantized on load changes the gate at a few tokens per 10k: one tag per precision.
        "radar_qwen3_4b_full", "radar_qwen3_4b_full_int8", "radar_qwen3_4b_full_nf4",
        *(f"radar_ckpts_{step}" for step in (*range(781, 20086, 781), 20086)),
        *(
            f"radar_abl_{variant}"
            for variant in (
                "causal", "qwen3_4b", "unconditioned", "left_to_right_ce", "frames3", "frames5", "frames30",
                "frames100", "loss_copy0p1_edit0p1", "loss_copy0p1_edit0p5", "loss_copy0p1_edit5",
                "loss_copy0p1_edit10", "loss_copy0p5_edit0p5", "loss_copy1_edit1", "loss_copy2_edit2",
                "loss_copy5_edit5", "loss_copy10_edit10",
            )
        ),
        # The prompted LLMs' surrogate twins and ShinrAI, all with an `llm_replacements` ledger; their maskers
        # (`gemma4_e4b`, `qwen38_27b`) write `[MASKED_*]` tags.
        "gemma4_e4b_replace", "qwen38_27b_replace", "shinrai_pii",
    }
)


def is_rewrite_scrubber(name: str) -> bool:
    """`<masker>_faker` (Faker surrogates swapped in for a masker's tags) carries values, so it reads as a rewriter.

    A `<rewriter>_masked` tag (the same detector writing `[MASKED]`) is a masker: do not add one to the set.
    """
    return name.endswith("_faker") or name in REWRITE_SCRUBBERS
