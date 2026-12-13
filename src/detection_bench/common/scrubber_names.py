"""The file-name conventions for scrubber variants shared by the evaluation notebooks."""

from __future__ import annotations

import re

PRESIDIO = "presidio"
# `presidio_t07` is presidio run with `--score-threshold 0.7`; the notebooks fold it onto `presidio`.
PRESIDIO_VARIANT_RE = re.compile(r"^presidio_t(\d+)$")
# `radar_ckpts_<step>` is one checkpoint of PII-RADAR revision `radar_ckpts` (saved every 781 steps, the epoch ending
# at step 20086), one tag per step so the checkpoints' outputs and eval caches sit side by side
# (`bash_scripts/detection_bench/run_radar_checkpoints.sbatch`). They are a training curve rather than 26 systems, so
# they stay out of `plot_utils.FANCY_NAMES`.
RADAR_CHECKPOINT_PREFIX = "radar_ckpts_"
RADAR_CHECKPOINT_STEPS: tuple[int, ...] = (*range(781, 20086, 781), 20086)
RADAR_CHECKPOINT_TAGS: tuple[str, ...] = tuple(f"{RADAR_CHECKPOINT_PREFIX}{step}" for step in RADAR_CHECKPOINT_STEPS)
# `radar_abl_<variant>` is one ablation of the final_radar recipe (PII-RADAR revision `abl_<variant>`), every run
# stopped at step 7810 with the LR schedule kept, so they compare with one another and with `radar_ckpts_7810`, not
# with a finished run (`bash_scripts/detection_bench/run_radar_ablations.sbatch`). `0p1` spells 0.1. An ablation study
# rather than 17 systems, so they stay out of `plot_utils.FANCY_NAMES` like the checkpoints.
RADAR_ABLATION_PREFIX = "radar_abl_"
RADAR_ABLATIONS: tuple[str, ...] = (
    "causal",
    "qwen3_4b",
    "unconditioned",
    "left_to_right_ce",
    "frames3",
    "frames5",
    "frames30",
    "frames100",
    "loss_copy0p1_edit0p1",
    "loss_copy0p1_edit0p5",
    "loss_copy0p1_edit5",
    "loss_copy0p1_edit10",
    "loss_copy0p5_edit0p5",
    "loss_copy1_edit1",
    "loss_copy2_edit2",
    "loss_copy5_edit5",
    "loss_copy10_edit10",
)
RADAR_ABLATION_TAGS: tuple[str, ...] = tuple(f"{RADAR_ABLATION_PREFIX}{variant}" for variant in RADAR_ABLATIONS)
# Scrubbers that rewrite prose (surrogate values in place) instead of emitting `[MASKED_*]` tokens; their masks never
# align. Each checkpoint, profile pool and quantization of PII-RADAR is its own tag so their outputs and eval caches
# never overwrite each other. `radar_redact` (gate-only, `--mode redact`) masks as `[MASKED_PII]`, so it is not here.
REWRITE_SCRUBBERS = frozenset(
    {
        "privasis_cleaner",
        "privasis_cleaner_4b",
        "privasis_cleaner_4b_replace",
        "privasis_cleaner_replace",
        "anonymizer_0_6b",
        "anonymizer_1_7b",
        "anonymizer_4b",
        "openpipe_radar",
        "radar",
        "radar_cosine",
        "radar_text",
        "radar_text_eq_fft",
        "radar_lora64",
        "radar_lora_eq",
        "radar_lora_full",
        "radar_lora_2x",
        "radar_lora8",
        "radar_lora8_2x",
        "radar_lora8_10x",
        "radar_ip_gurom",
        "radar_final",
        "pii_radar",
        "pii_radar_fakerpool",
        "pii_radar_mixedpool",
        "pii_radar_packed",
        "radar_benchmaxx_stop7810",
        "radar_benchmaxx_v2pool",
        "pii_radar_multipersonal",
        "radar_qwen3_4b_full",
        "radar_qwen3_4b_full_int8",
        "radar_qwen3_4b_full_nf4",
        *RADAR_CHECKPOINT_TAGS,
        *RADAR_ABLATION_TAGS,
        # The prompted LLMs' surrogate twins (`commands.derive_llm_surrogates`) and innovius' ShinrAI anonymizer, all
        # with an `llm_replacements` ledger; their maskers (`gemma4_e4b`, `qwen38_27b`) write `[MASKED_*]` tags.
        "gemma4_e4b_replace",
        "qwen38_27b_replace",
        "shinrai_pii",
    }
)
# A `<rewriter>_masked` model tag (the same detector writing `[MASKED]` instead of a surrogate) reads as a masker,
# which is what it is -- there is no surrogate side to its output. Do not add one to the set.
ANONYMIZER_PREFIX = "anonymizer_"
# `<masker>_faker` is a masker's own output with Faker surrogates swapped in for its `[MASKED_*]` tags
# (`commands.faker_replace`). The text then carries values rather than masks, so it reads as a rewriter
# even though the detection came from a masker.
FAKER_SUFFIX = "_faker"


def base_scrubber(name: str) -> str:
    """`presidio_t07` and `presidio_faker` -> `presidio`; every other name is its own base."""
    stem = name.removesuffix(FAKER_SUFFIX)
    return PRESIDIO if PRESIDIO_VARIANT_RE.match(stem) else stem


def presidio_threshold(name: str) -> float | None:
    """The score threshold encoded in a presidio variant name (`presidio` is 0.0), None for other scrubbers."""
    if name == PRESIDIO:
        return 0.0
    match = PRESIDIO_VARIANT_RE.match(name)
    if match is None:
        return None
    digits = match.group(1)
    return float(f"{digits[0]}.{digits[1:]}")


def is_faker_radar(name: str) -> bool:
    return name.endswith(FAKER_SUFFIX)


def is_rewrite_scrubber(name: str) -> bool:
    return is_faker_radar(name) or base_scrubber(name) in REWRITE_SCRUBBERS


def is_anonymizer(name: str) -> bool:
    return name.startswith(ANONYMIZER_PREFIX)
