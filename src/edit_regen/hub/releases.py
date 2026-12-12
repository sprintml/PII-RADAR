"""The ReGen builds this repository keeps, one row per revision.

A *revision* names one training run: the checkpoint an evaluation scores and,
when the run is worth publishing, the standalone Hub directory the exporter
writes from it.  ``main`` is ReGen; every other row is an alternative kept
because it is worth comparing against ``main`` -- another topology, another
mixture, another budget.

Registering a run is the whole of "this model is worth evaluating": the
evaluators restore every ``model.*`` section from the ``resolved_config.yaml``
the run saved beside its checkpoint, so a row only has to name the run, the
preset whose *data* section the benchmarks are read under, and what the run is.
Every revision exports, ``card`` defaulting to ReGen's: an export is a build
under evaluation, and only a revision actually published to the Hub needs a
card written for it.

    python -m src.edit_regen.hub.releases                           # what is registered
    python -m src.edit_regen.hub.export --revision lora_rank64
    bash bash_scripts/eval/regen_detection.bash revision=lora_rank64 ...

`--overrides` prints the same expansion for any other evaluator:

    python -m src.edit_regen.evaluate \
        $(python -m src.edit_regen.hub.releases --overrides lora_rank64) \
        evaluation.phase=gate
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

# Runs live under this root, named by their experiment_name, which is also what
# `trainer.output_dir` derives from: naming the experiment is enough for an
# evaluator to find both the checkpoint and the config it was trained under.
RUNS = Path("outputs/regen")
CARDS = Path(__file__).with_name("cards")
EXPORTS = Path("outputs/hub")

# The 10M pool cache an exported model samples profiles from.
#
# `rendered_v1` is the cache whose rows are rendered through
# `synthesis.render_row_normalizer`, which is what the template build renders a
# drawn profile through -- so a sampled prefix is one the model was trained
# against, down to the IPv6 addresses and the alphanumeric postcodes. A cache
# built before that states IPv4 and digits only. A revision trained on another
# pool names that one in its row: `inspect_pool` checks the schema and the
# tokenizer, not the row normalizer, so nothing else would catch the mismatch.
DEFAULT_POOL = "data/10M_profiles/cache/10M_profiles_rendered_v1_qwen3_0.6B"

DEFAULT_REVISION = "main"


def _training_order(path: Path) -> tuple[int, int]:
    """A ``checkpoint-<step>`` snapshot sorts by its step; the run's own final checkpoint after them all."""
    prefix, _, step = path.parent.name.rpartition("-")
    return (0, int(step)) if prefix == "checkpoint" and step.isdigit() else (1, 0)


@dataclass(frozen=True)
class Release:
    """One named ReGen build: which run it is, and what may be done with it."""

    revision: str
    run: str
    description: str
    # The preset decides the data section the benchmarks are tokenized under;
    # the model topology comes from the run's own resolved_config.yaml.
    preset: str = "regen/text_profile_ctc"
    # The run's final checkpoint, not a mid-training snapshot: what is released
    # and benchmarked is the model the run ended at.
    checkpoint_file: str = "model.pth"
    # Shipped as the export's README.md. The default describes `main`; a
    # revision published on its own needs its own.
    card: str = "ReGen.md"
    pool: str = DEFAULT_POOL
    export_directory: str | None = None
    # A glob under the run directory naming the checkpoints to ship as trained
    # tensors (``checkpoint-*/model.pth``, or the final ``model.pth`` alone):
    # the export then ships each one's adapters and heads and loads the stock
    # decoder under them, rather than one merged copy of the decoder per
    # checkpoint. ``checkpoint_file`` stays the one evaluators score.
    checkpoints: str | None = None

    @property
    def checkpoint(self) -> Path:
        return RUNS / self.run / self.checkpoint_file

    @property
    def checkpoint_paths(self) -> list[Path]:
        """Every checkpoint the export ships, in training order."""
        if self.checkpoints is None:
            return [self.checkpoint]
        return sorted((RUNS / self.run).glob(self.checkpoints), key=_training_order)

    @property
    def run_config(self) -> Path:
        return RUNS / self.run / "resolved_config.yaml"

    @property
    def directory(self) -> Path:
        """Where `hub.export` writes this revision (a symlink, on this cluster)."""
        if self.export_directory is not None:
            return Path(self.export_directory)
        return EXPORTS / ("ReGen" if self.revision == DEFAULT_REVISION else f"ReGen-{self.revision}")

    @property
    def card_path(self) -> Path:
        return CARDS / self.card

    def overrides(self) -> list[str]:
        """The Hydra overrides that point an evaluator at this revision."""
        return [
            f"experiment_name={self.run}",
            f"preset={self.preset}",
            f"evaluation.target_ckpt_path={self.checkpoint}",
        ]


def _ablation(name: str, change: str, *, steps: int = 20086, **fields) -> Release:
    """One `regen/ablation/<name>` run: final_regen's recipe with one change.

    Every ablation trained on CISPA's caches and stopped at step 7810 with the
    full run's cosine schedule, so they compare with one another, not with
    final_regen's finished run (20127 steps on this cluster's caches). Each
    ships its final checkpoint as trained tensors over the stock decoder.
    """
    return Release(
        revision=f"abl_{name}",
        run=f"ip_regen_lora_{name}",
        description=f"ablation of final_regen's recipe: {change}; stopped at step 7810 of {steps}, LR schedule kept",
        checkpoints="model.pth",
        **fields,
    )


RELEASES: dict[str, Release] = {
    release.revision: release
    for release in (
        Release(
            revision="main",
            run="regen_text_profile_ctc_multilingual_300k",
            description="ReGen: dense Qwen3-0.6B, 300k documents of the 30-language mixture",
        ),
        Release(
            revision="lora_rank64",
            run="regen_text_profile_ctc_multilingual_300k_lora",
            description="the same mixture and budget on rank-64 LoRA adapters, copy and edit losses at 0.1",
        ),
        Release(
            revision="lora_eq",
            run="regen_mult_300k_lora_eq",
            description="the rank-64 LoRA run with the copy and edit losses weighted 1.0, not 0.1",
        ),
        Release(
            revision="lora_full",
            run="regen_text_profile_ctc_multilingual_lora",
            description="the rank-64 LoRA run on the full 30-language mixture, not the 300k stride",
        ),
        Release(
            revision="lora_2x",
            run="mult_300k_lora_2x_edit",
            description="the 300k rank-64 LoRA run with the edit loss weighted 2.0, copy left at 0.1",
        ),
        Release(
            revision="lora8",
            run="mult_300k_lora8",
            description="the 300k LoRA run at rank 8, not rank 64",
        ),
        Release(
            revision="lora8_2x",
            run="mult_lora8_2x",
            description="rank 8 on the full mixture with the edit loss at 2.0, cosine rather than constant",
        ),
        Release(
            revision="lora8_10x",
            run="mult_lora8_10x",
            description="lora8_2x with both loss weights raised: copy 1.0 and edit 10.0, not 0.1 and 2.0",
        ),
        Release(
            revision="regen_ip_gurom",
            run="lora_2x_ip_finetune",
            description="mult_lora_2x (rank 64, full mixture, edit 2.0) fine-tuned one pass on the 100k"
            " IP-inserted templates, learning rates a tenth, cosine after a 5% warmup",
        ),
        Release(
            revision="final_regen",
            run="ip_regen_lora",
            description="rank-64 LoRA trained from scratch on the full mixture plus the 100k IP-inserted"
            " templates, copy 0.1 and edit 2.0, cosine at 1e-4",
        ),
        Release(
            revision="regen_new_better",
            run="new_ip_regen",
            description="final_regen's recipe on the IP templates rebuilt 2026-09-25: the address stands"
            " unlabeled in front of a random word at least five words clear of other PII, not under"
            " an `IP:` label beside a slot; 93.3k documents, the 5.3k templates with no such word skipped",
        ),
        Release(
            revision="regen_ckpts",
            run="new_ip_regen_ckpt",
            description="regen_new_better's recipe rerun under seed 33243, saving every 781 steps; ships all"
            " 26 checkpoints of the epoch, the final one (step 20086) scored",
            checkpoints="checkpoint-*/model.pth",
        ),
        _ablation("causal", "causal attention, not bidirectional"),
        _ablation("left_to_right_ce", "each span's frames trained by cross-entropy on the replacement then a PAD"
                  " stop, and read left to right up to the first PAD, not CTC"),
        _ablation("unconditioned", "no profile: rows are the document alone (non_conditioned_regen)",
                  preset="regen/ablation/unconditioned"),
        _ablation("qwen3_4b", "the Qwen3-4B backbone, not Qwen3-0.6B (2 rows per device, the same global batch)"),
        _ablation("frames3", "3 frames per source token, not 10, on caches rebuilt at that factor", steps=19615),
        _ablation("frames5", "5 frames per source token, not 10, on caches rebuilt at that factor", steps=20037),
        _ablation("frames30", "30 frames per source token, not 10, on final_regen's factor-10 caches unchanged"
                  " (every document that fits 10 frames fits 30, so the rows are final_regen's)"),
        _ablation("frames100", "100 frames per source token, not 10, on final_regen's factor-10 caches unchanged"
                  " (every document that fits 10 frames fits 100, so the rows are final_regen's)"),
        _ablation("loss_copy1_edit1", "copy and edit loss weights 1 and 1, not 0.1 and 2 (token 1)"),
        _ablation("loss_copy0p1_edit0p1", "copy and edit loss weights 0.1 and 0.1, not 0.1 and 2 (token 1)"),
        _ablation("loss_copy0p5_edit0p5", "copy and edit loss weights 0.5 and 0.5, not 0.1 and 2 (token 1)"),
        _ablation("loss_copy2_edit2", "copy and edit loss weights 2 and 2, not 0.1 and 2 (token 1)"),
        _ablation("loss_copy5_edit5", "copy and edit loss weights 5 and 5, not 0.1 and 2 (token 1)"),
        _ablation("loss_copy10_edit10", "copy and edit loss weights 10 and 10, not 0.1 and 2 (token 1)"),
        _ablation("loss_copy0p1_edit0p5", "copy and edit loss weights 0.1 and 0.5, not 0.1 and 2 (token 1)"),
        _ablation("loss_copy0p1_edit5", "copy and edit loss weights 0.1 and 5, not 0.1 and 2 (token 1)"),
        _ablation("loss_copy0p1_edit10", "copy and edit loss weights 0.1 and 10, not 0.1 and 2 (token 1)"),
        # final_regen's recipe on the benchmaxx mixture; its profiles carry six
        # more fields, which the export reads from the run's own mixture.
        Release(
            revision="benchmaxx",
            run="benchmaxx",
            description="final_regen's recipe on the benchmaxx mixture: v2 templates and profiles, with username, "
            "url, employer, occupation, generic_id and iban (ACCOUNT_NUMBER and IBAN) as edits; trained on "
            "CISPA's caches to the end of its schedule, 20104 steps",
            preset="regen/benchmaxx",
            checkpoints="model.pth",
        ),
        Release(
            revision="benchmaxx_stop7810",
            run="benchmaxx_stop7810",
            description="the benchmaxx run stopped at step 7810 of 20104 with the LR schedule kept, the abl_* rows' "
            "budget: final_regen's recipe on the v2 templates and profiles with six more edited fields",
            preset="regen/benchmaxx",
            checkpoints="model.pth",
        ),
        # Four profiles in every prefix; the export records it as prefix_profiles.
        Release(
            revision="multiperson",
            run="multiperson",
            description="regen_new_better's recipe with four target profiles in the prefix, one per line: the v7 "
            "templates carry dataset_templates_multiperson/old_pii's order persons, person k is rewritten towards "
            "line (k-1) mod 4 + 1 and the lines no person reaches hold distractors; trained on CISPA's caches to "
            "the end of its schedule, 20086 steps",
            preset="regen/multiperson",
            checkpoints="model.pth",
        ),
        Release(
            revision="qwen3_4b_full",
            run="ip_regen_lora_qwen3_4b_full",
            description="final_regen's recipe on the Qwen3-4B backbone, not Qwen3-0.6B, trained on CISPA's caches "
            "to the end of its schedule, 20086 steps (abl_qwen3_4b is the same recipe cut at step 7810); trained "
            "on JURECA's H100s at 8 rows per device with the same global batch of 128, validating every 2000 steps",
            checkpoints="model.pth",
        ),
    )
}

if DEFAULT_REVISION not in RELEASES:
    raise RuntimeError(f"the default revision {DEFAULT_REVISION!r} is not registered")


def resolve(revision: str | None = None) -> Release:
    """The registered build named ``revision``; ``None`` is the default one."""
    name = DEFAULT_REVISION if revision is None else revision
    try:
        return RELEASES[name]
    except KeyError:
        known = ", ".join(sorted(RELEASES))
        raise KeyError(f"unknown ReGen revision {name!r}; registered: {known}") from None


FIELDS = ("run", "description", "preset", "checkpoint", "checkpoints", "run_config", "directory", "card", "pool")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("revision", nargs="?", help="a registered revision; omitted lists them all")
    parser.add_argument("--overrides", action="store_true", help="print the evaluator overrides for the revision")
    parser.add_argument("--field", choices=FIELDS, help="print one field of the revision")
    args = parser.parse_args(argv)
    if args.revision is None:
        if args.overrides or args.field:
            parser.error("--overrides and --field need a revision")
        width = max(len(name) for name in RELEASES)
        for name, release in RELEASES.items():
            print(f"{name:<{width}}  {release.run}")
            print(f"{'':<{width}}  {release.description}")
        return 0
    try:
        release = resolve(args.revision)
    except KeyError as error:
        print(error.args[0], file=sys.stderr)
        return 2
    if args.overrides:
        print(" ".join(release.overrides()))
    elif args.field:
        print(getattr(release, args.field) or "")
    else:
        for field_name in FIELDS:
            print(f"{field_name}: {getattr(release, field_name) or ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
