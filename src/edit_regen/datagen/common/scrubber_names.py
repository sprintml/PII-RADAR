"""The file-name conventions for scrubber variants shared by the evaluation notebooks."""

from __future__ import annotations

import re

PRESIDIO = "presidio"
# `presidio_t07` is presidio run with `--score-threshold 0.7`; the notebooks fold it onto `presidio`.
PRESIDIO_VARIANT_RE = re.compile(r"^presidio_t(\d+)$")
# Scrubbers that rewrite prose instead of emitting `[MASKED_*]` tokens; their masks never align.
# `openpipe_regen` is openpipe under `--mode replace` (Faker surrogates in place); `privasis_cleaner_replace` is
# the Privasis cleaner under `--mode replace` (asked for fictitious same-type values instead of deletions), and
# `privasis_cleaner_4b` / `privasis_cleaner_4b_replace` are the same two instructions on the 4B checkpoint; `regen`
# is the SprintML ReGen editor (surrogate identity sampled from its profile prior, `regen_replacements` ledger).
# `regen_cosine` is the same editor exported from the cosine-schedule training run (`ReGen-cosine`), a separate tag
# so the two checkpoints' outputs and eval caches never overwrite each other. `regen_text` is the text-conditioned
# release (`ReGen-Text`), which draws the surrogate identity from the 10.67M-profile training pool instead of a
# DDIM prior and records it per document in `regen_profiles`; again its own tag, for the same reason.
# `regen_text_eq_fft` is the 09-16 LoRA export of that same text-conditioned release, kept beside `regen_text` (now
# the 09-17 full fine-tune) so the two checkpoints can be compared in one table.
# `regen_redact` (the same wrapper under `--mode redact`, gate-only `ReGen-detection` export) masks its gated spans
# as `[MASKED_PII]` and writes no ledger, so it stays a masker. `regen_lora8_2x` / `regen_lora8_10x` are the LoRA r8
# export run with a 2x / 10x edit budget (`slurms/merge_regen_lora8_variants.sbatch`), rewriters like `regen_lora8`.
# `regen_ckpts_<step>` is one checkpoint of ReGen revision `regen_ckpts` (run `new_ip_regen_ckpt`: the
# `regen_new_better` recipe rerun under seed 33243, saved every 781 steps, the epoch ending at step 20086), one tag per
# training step so the 26 checkpoints' outputs and eval caches sit side by side (`slurms/run_regen_checkpoints.sbatch`).
# They are a training curve rather than 26 systems, so they stay out of `plot_utils.FANCY_NAMES`.
REGEN_CHECKPOINT_PREFIX = "regen_ckpts_"
REGEN_CHECKPOINT_STEPS: tuple[int, ...] = (*range(781, 20086, 781), 20086)
REGEN_CHECKPOINT_TAGS: tuple[str, ...] = tuple(f"{REGEN_CHECKPOINT_PREFIX}{step}" for step in REGEN_CHECKPOINT_STEPS)
# `regen_abl_<variant>` is one ablation of the final_regen recipe, exported 10-09 as ReGen revision `abl_<variant>`
# (`ReGen-abl_<variant>`, run `ip_regen_lora_<variant>`): every run stopped at step 7810 of its schedule with the LR
# schedule kept, so they compare with one another and with `regen_ckpts_7810`, not with a finished run
# (`slurms/run_regen_ablations.sbatch`). Grouped as architecture (causal attention, the Qwen3-4B backbone, no profile),
# objective (left-to-right cross-entropy instead of CTC, 3 / 5 / 30 / 100 frames per token instead of 10) and copy /
# edit loss weights (`0p1` spells 0.1; the recipe's own weights are 0.1 / 2). frames30 and frames100 were exported
# 11-08 and 11-09 and scrubbed with `slurms/submit_regen_revision.sh`. An ablation study rather than 17 systems, so
# they stay out of `plot_utils.FANCY_NAMES` like the checkpoints.
REGEN_ABLATION_PREFIX = "regen_abl_"
REGEN_ABLATIONS: tuple[str, ...] = (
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
REGEN_ABLATION_TAGS: tuple[str, ...] = tuple(f"{REGEN_ABLATION_PREFIX}{variant}" for variant in REGEN_ABLATIONS)
REWRITE_SCRUBBERS = frozenset(
    {
        "privasis_cleaner",
        "privasis_cleaner_4b",
        "privasis_cleaner_4b_replace",
        "privasis_cleaner_replace",
        "anonymizer_0_6b",
        "anonymizer_1_7b",
        "anonymizer_4b",
        "openpipe_regen",
        "regen",
        "regen_cosine",
        "regen_text",
        "regen_text_eq_fft",
        "regen_lora64",
        "regen_lora_eq",
        "regen_lora_full",
        "regen_lora_2x",
        "regen_lora8",
        "regen_lora8_2x",
        "regen_lora8_10x",
        "regen_ip_gurom",
        "regen_final",
        "regen_new_better",
        # The same export sampling its profiles from 1M default Faker (en_US) profiles instead of our bank
        # (`scripts/build_faker_profile_pool.py`, `run_scrub --regen-profile-pool`, 11-06).
        "regen_new_better_fakerpool",
        # The same export sampling from 1M of our profiles with their field groups mixed across people
        # (`scripts/build_mixed_profile_pool.py`, 11-07), to test whether a consistent profile matters.
        "regen_new_better_mixedpool",
        # The same export with packed batches (`run_scrub --regen-packed`, 11-07): one padding-free row per batch,
        # newer PyTorch; timed and checked against the padded outputs by `slurms/time_cost_comparison.sbatch`.
        "regen_new_better_packed",
        # ReGen revision `benchmaxx` (`ReGen-benchmaxx`, 10-11): the final_regen recipe trained to the end of its
        # schedule on the benchmaxx mixture, whose v2 profiles add username, url, employer, occupation, generic_id and
        # iban to the edited fields (`slurms/submit_regen_revision.sh`). `regen_benchmaxx_v2pool` conditions it on the
        # 27-field profile pool it was trained against (`data/regen_profile_pools/`, `run_scrub --regen-profile-pool`);
        # the run on the 21-field v1 pool its export records (`regen_benchmaxx`) was deleted on 10-14.
        # `regen_benchmaxx_stop7810` is the same run stopped at step 7810 of 20104 with the LR schedule kept, the budget
        # of the `regen_abl_*` ablations, still on the v1 pool.
        "regen_benchmaxx_stop7810",
        "regen_benchmaxx_v2pool",
        # ReGen revision `multiperson` (`ReGen-multiperson`, 10-21): the regen_new_better recipe with four target
        # profiles in the prefix, one per line; person k of a document (order of first mention) is rewritten towards
        # line (k-1) mod 4 + 1 and the lines no person reaches hold pool draws. Trained to the end of its schedule on
        # the v7 templates plus dataset_templates_multiperson/old_pii, sampled from the 21-field v1 pool its export
        # records, so `regen_profiles` holds the four lines joined by newlines (`replaced_spans.profiles_of`).
        "regen_multiperson",
        # ReGen revision `qwen3_4b_full` (`ReGen-qwen3_4b_full`, 10-22): a LoRA over the stock Qwen/Qwen3-4B decoder,
        # sampled from the 21-field v1 pool its export records; run in the `dawac_zasoby` GPU placeholders on 10-23.
        "regen_qwen3_4b_full",
        # The same export with its frozen decoder quantized on load (`run_scrub --regen-quantization int8` / `nf4`,
        # `src/pii_detect/regen_quantization.py`, 10-23): the trained tensors are untouched, but the gate differs from
        # the bf16 run at a few tokens per 10k, so each precision is its own tag.
        "regen_qwen3_4b_full_int8",
        "regen_qwen3_4b_full_nf4",
        *REGEN_CHECKPOINT_TAGS,
        *REGEN_ABLATION_TAGS,
        # The prompted LLMs' surrogate twins (`scripts/derive_llm_surrogates`) and innovius' ShinrAI anonymizer, all
        # with an `llm_replacements` ledger; their maskers (`gemma4_e4b`, `qwen38_27b`) write `[MASKED_*]` tags.
        "gemma4_e4b_replace",
        "qwen38_27b_replace",
        "shinrai_pii",
    }
)
# A `<rewriter>_masked` model tag (`anonymizer_4b_masked`, `regen_lora_2x_masked`, `privasis_cleaner_masked`,
# `privasis_cleaner_4b_masked`: the same detector writing `[MASKED]` instead of a surrogate) is not in
# `REWRITE_SCRUBBERS` and so reads as a masker, which is what it is -- there is no surrogate side to its output.
# Do not add one to the set.
ANONYMIZER_PREFIX = "anonymizer_"
# `<masker>_faker` is a masker's own output with Faker surrogates swapped in for its `[MASKED_*]` tags
# (`scripts/faker_replace`). The text then carries values rather than masks, so it reads as a rewriter
# even though the detection came from a masker.
FAKER_SUFFIX = "_faker"


def base_scrubber(name: str) -> str:
    """`presidio_t07` and `presidio_faker` -> `presidio`; every other name is its own base."""
    stem = name[: -len(FAKER_SUFFIX)] if is_faker_regen(name) else name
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


def is_faker_regen(name: str) -> bool:
    return name.endswith(FAKER_SUFFIX)


def is_rewrite_scrubber(name: str) -> bool:
    return is_faker_regen(name) or base_scrubber(name) in REWRITE_SCRUBBERS


def is_anonymizer(name: str) -> bool:
    return name.startswith(ANONYMIZER_PREFIX)
