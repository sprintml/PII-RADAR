"""Build the multi-person training templates (`datagen/templates/multi_person/`): census, plan, build, check, report.

    python -m src.edit_regen.datagen.commands.build_multi_person_templates census --workers 32
    python -m src.edit_regen.datagen.commands.build_multi_person_templates plan
    python -m src.edit_regen.datagen.commands.build_multi_person_templates build --workers 32 --overwrite
    python -m src.edit_regen.datagen.commands.build_multi_person_templates check
    python -m src.edit_regen.datagen.commands.build_multi_person_templates report
    python -m src.edit_regen.datagen.commands.build_multi_person_templates eval-set

Every command takes the same build options, so `plan`, `build`, `check` and `report` agree on them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from src.edit_regen.datagen.common.paths import TEMPLATES_ROOT
from src.edit_regen.datagen.templates.multi_person import build as mp_build
from src.edit_regen.datagen.templates.multi_person import census as mp_census
from src.edit_regen.datagen.templates.multi_person import check as mp_check
from src.edit_regen.datagen.templates.multi_person import common as mp
from src.edit_regen.datagen.templates.multi_person import plan as mp_plan
from src.edit_regen.datagen.templates.multi_person import report as mp_report
from src.edit_regen.datagen.templates.multi_person.common import Settings

app = typer.Typer(add_completion=False)

TargetsOption = Annotated[
    str, typer.Option("--per-k", help="Documents per number of persons, e.g. 1=10000,2=15000,3=15000,4=40000.")
]
MinGroupsOption = Annotated[int, typer.Option("--min-groups", help="Core groups a first-choice block's person holds.")]
FallbackOption = Annotated[int, typer.Option("--fallback-groups", help="Core groups of a fallback block's person.")]
MaxUsesOption = Annotated[int, typer.Option("--max-uses", help="Documents one block may appear in.")]
TemperOption = Annotated[float, typer.Option("--temper", help="Language weight = rich pool ** temper.")]
HybridOption = Annotated[float, typer.Option("--hybrid-share", help="Share of K=3 and K=4 made as hybrids.")]
HeaderOption = Annotated[float, typer.Option("--header-share", help="Share of K>=2 merged documents with a header.")]
TokensOption = Annotated[int, typer.Option("--max-tokens", help="Qwen3 tokens of a document, values filled in.")]
ValidationOption = Annotated[int, typer.Option("--validation-percent", help="regen_train's validation percent.")]
SeedOption = Annotated[int, typer.Option("--seed")]
WorkersOption = Annotated[int, typer.Option("--workers")]
WorkDirOption = Annotated[Path, typer.Option("--work-dir")]
OutRootOption = Annotated[Path, typer.Option("--out-root", help="Templates root the source directory is written to.")]


def parse_targets(text: str) -> dict[int, int]:
    """`1=10000,2=15000` -> {1: 10000, 2: 15000}."""
    targets = {}
    for item in filter(None, (part.strip() for part in text.split(","))):
        k, _, count = item.partition("=")
        if int(k) not in mp.K_VALUES:
            raise typer.BadParameter(f"K must be one of {mp.K_VALUES}, got {k}")
        targets[int(k)] = int(count)
    return targets


def settings_from(
    per_k: str,
    min_groups: int,
    fallback_groups: int,
    max_uses: int,
    temper: float,
    hybrid_share: float,
    header_share: float,
    max_tokens: int,
    validation_percent: int,
    seed: int,
) -> Settings:
    """The build settings from the shared options."""
    return Settings(
        targets=parse_targets(per_k),
        min_groups=min_groups,
        fallback_groups=fallback_groups,
        max_uses=max_uses,
        temper=temper,
        hybrid_share=hybrid_share,
        header_share=header_share,
        max_tokens=max_tokens,
        validation_percent=validation_percent,
        seed=seed,
    )


DEFAULT_PER_K = ",".join(f"{k}={n}" for k, n in mp.DEFAULT_TARGETS.items())


@app.command()
def census(
    workers: WorkersOption = 32,
    work_dir: WorkDirOption = mp.WORK_DIR,
    templates_root: Annotated[Path, typer.Option("--templates-root")] = TEMPLATES_ROOT,
) -> None:
    """Census every OpenPII and Privasis template as a block (eligibility, persons, groups, tokens, bucket)."""
    tally = mp_census.census(templates_root=templates_root, work_dir=work_dir, workers=workers)
    for key, count in tally.items():
        typer.echo(f"{key:<40} {count:>10,}")


@app.command()
def plan(
    per_k: TargetsOption = DEFAULT_PER_K,
    min_groups: MinGroupsOption = mp.DEFAULT_MIN_GROUPS,
    fallback_groups: FallbackOption = mp.DEFAULT_FALLBACK_GROUPS,
    max_uses: MaxUsesOption = mp.DEFAULT_MAX_USES,
    temper: TemperOption = mp.DEFAULT_TEMPER,
    hybrid_share: HybridOption = mp.DEFAULT_HYBRID_SHARE,
    header_share: HeaderOption = mp.DEFAULT_HEADER_SHARE,
    max_tokens: TokensOption = mp.DEFAULT_MAX_TOKENS,
    validation_percent: ValidationOption = mp.VALIDATION_PERCENT,
    seed: SeedOption = mp.DEFAULT_SEED,
    work_dir: WorkDirOption = mp.WORK_DIR,
) -> None:
    """Print the block pools and the quotas the census allows, and write them to `quotas.json`."""
    settings = settings_from(
        per_k, min_groups, fallback_groups, max_uses, temper, hybrid_share, header_share, max_tokens,
        validation_percent, seed,
    )
    blocks = mp_plan.candidates(mp_census.load_census(work_dir), settings)
    quotas = mp_plan.plan_quotas(blocks, settings)
    typer.echo("single blocks per language (rich = min-groups+):")
    typer.echo(mp_plan.single_pools(blocks).to_string())
    typer.echo(f"natural records per K: {mp_plan.natural_counts(blocks)}")
    payload = mp_plan.write_quotas(work_dir, settings, quotas)
    typer.echo(json.dumps(payload["quotas"], indent=1))


@app.command()
def build(
    per_k: TargetsOption = DEFAULT_PER_K,
    min_groups: MinGroupsOption = mp.DEFAULT_MIN_GROUPS,
    fallback_groups: FallbackOption = mp.DEFAULT_FALLBACK_GROUPS,
    max_uses: MaxUsesOption = mp.DEFAULT_MAX_USES,
    temper: TemperOption = mp.DEFAULT_TEMPER,
    hybrid_share: HybridOption = mp.DEFAULT_HYBRID_SHARE,
    header_share: HeaderOption = mp.DEFAULT_HEADER_SHARE,
    max_tokens: TokensOption = mp.DEFAULT_MAX_TOKENS,
    validation_percent: ValidationOption = mp.VALIDATION_PERCENT,
    seed: SeedOption = mp.DEFAULT_SEED,
    work_dir: WorkDirOption = mp.WORK_DIR,
    out_root: OutRootOption = TEMPLATES_ROOT,
    templates_root: Annotated[Path, typer.Option("--templates-root")] = TEMPLATES_ROOT,
    workers: WorkersOption = 32,
    num_shards: Annotated[int, typer.Option("--num-shards")] = mp.DEFAULT_NUM_SHARDS,
    jsonl: Annotated[bool, typer.Option("--jsonl/--no-jsonl")] = True,
    overwrite: Annotated[bool, typer.Option("--overwrite")] = False,
) -> None:
    """Plan, assemble and write the dataset; the manifest is written last."""
    settings = settings_from(
        per_k, min_groups, fallback_groups, max_uses, temper, hybrid_share, header_share, max_tokens,
        validation_percent, seed,
    )
    payload = mp_build.build(
        settings,
        templates_root=templates_root,
        out_root=out_root,
        work_dir=work_dir,
        workers=workers,
        num_shards=num_shards,
        jsonl=jsonl,
        overwrite=overwrite,
    )
    typer.echo(json.dumps({key: payload[key] for key in ("n_rows", "rows_by_composition", "build_stats")}, indent=1))


@app.command()
def check(
    fallback_groups: FallbackOption = mp.DEFAULT_FALLBACK_GROUPS,
    max_tokens: TokensOption = mp.DEFAULT_MAX_TOKENS,
    validation_percent: ValidationOption = mp.VALIDATION_PERCENT,
    out_root: OutRootOption = TEMPLATES_ROOT,
    workers: WorkersOption = 8,
    max_errors: Annotated[int, typer.Option("--max-errors")] = 30,
) -> None:
    """Check the contract's invariants on every row; exit 1 on any problem."""
    settings = Settings(fallback_groups=fallback_groups, max_tokens=max_tokens, validation_percent=validation_percent)
    result = mp_check.check(settings, out_root=out_root, workers=workers)
    for problem in result["problems"][:max_errors]:
        typer.echo(problem)
    typer.echo(f"{result['rows']:,} rows, {len(result['problems']):,} problems")
    if result["problems"]:
        raise typer.Exit(code=1)
    typer.echo("all invariants hold")


@app.command()
def report(
    per_k: TargetsOption = DEFAULT_PER_K,
    out_root: OutRootOption = TEMPLATES_ROOT,
    work_dir: WorkDirOption = mp.WORK_DIR,
) -> None:
    """Write and print the markdown report of the built dataset."""
    settings = Settings(targets=parse_targets(per_k))
    typer.echo(mp_report.report(settings, out_root=out_root, work_dir=work_dir))


@app.command("eval-set")
def eval_set(
    out_root: OutRootOption = TEMPLATES_ROOT,
    dest: Annotated[Path, typer.Option("--dest")] = mp.EVAL_SET_DIR,
) -> None:
    """Write the validation documents with their original values and per-span persons as JSONL."""
    count = mp_report.eval_set(out_root=out_root, dest=dest)
    typer.echo(f"{count:,} validation documents -> {dest}")


if __name__ == "__main__":
    app()
