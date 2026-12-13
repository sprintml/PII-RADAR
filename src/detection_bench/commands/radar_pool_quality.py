"""Replacement quality of PII-RADAR runs that differ only in the profile bank they draw from.

    uv run python -m src.detection_bench.commands.radar_pool_quality --system pii_radar --system pii_radar_fakerpool

The same five pooled measures as `notebooks/benchmark_shape_eval_ablations.ipynb` (its "shape summary"), over the
seven benchmarks, restricted to the kinds PII-RADAR claims, using the same modules:

- valid: share of replacements of the checkable kinds (email, phone, card number, ...) that pass a format check;
- from the profile / not from the profile: share of replacements that are (not) a value of the run's drawn profile;
- top-100 share: share of replacements that are one of the run's 100 most frequent values;
- distinct / spans: distinct replacement values per replaced span.

Writes `outputs/detection_bench/radar_profile_pool/pool_quality.csv`.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Final

import pandas as pd
import typer

from src.detection_bench.benchmarks import eval as bench
from src.detection_bench.benchmarks import (
    kind_scope,
    radar_checkpoints,
    radar_conditioning,
    replaced_spans,
    structural_checks,
    surrogate_outcomes,
    value_ranks,
    variety,
)
from src.detection_bench.benchmarks.labels import PII_KINDS
from src.detection_bench.benchmarks.registry import EVAL_BENCHMARK_NAMES
from src.detection_bench.common.paths import OUTPUTS_DIR, split_scrubbed_stem

OUT_DIR: Final = OUTPUTS_DIR / "radar_profile_pool"
SCOPE_KINDS: Final = frozenset(PII_KINDS)
KINDS: Final = tuple(kind for kind in structural_checks.VERIFIABLE_KINDS if kind in SCOPE_KINDS)
FROM_PROFILE: Final = f"{radar_conditioning.FROM_PROFILE_SHARE}_{radar_conditioning.OWN}"
LABEL_BY_SYSTEM: Final = {
    "pii_radar": "PII-RADAR, our profile bank",
    "pii_radar_fakerpool": "PII-RADAR, Faker profile bank",
}
COLUMNS: Final = {
    "valid": "Valid (checkable kinds)",
    "from_profile": "From the profile",
    "unrelated": "Not from the profile",
    "top100_share": "Top-100 share",
    "distinct_per_span": "Distinct / spans",
}

app = typer.Typer(add_completion=False)


def system_files(systems: Sequence[str]) -> list[Path]:
    """Every system's scrubbed file on each benchmark; stops if one is missing or incomplete."""
    paths = [p for p in bench.benchmark_files() if split_scrubbed_stem(p)[1] in systems]
    present = {(split_scrubbed_stem(p)[1], p.parent.name) for p in paths if bench.is_complete(p)}
    missing = [(s, b) for s in systems for b in EVAL_BENCHMARK_NAMES if (s, b) not in present]
    if missing:
        raise FileNotFoundError(f"Missing or incomplete scrubbed files: {missing}")
    return [p for p in paths if split_scrubbed_stem(p)[1] in systems]


def own_rows(frame: pd.DataFrame, system: str) -> pd.DataFrame:
    # Re-indexed from 0 so the conditioning cache key matches the notebook's.
    return (
        frame[frame[replaced_spans.SCRUBBER].eq(system)]
        .reset_index(drop=True)
        .astype({replaced_spans.RECORD_ID: "int64"})
    )


def quality(systems: Sequence[str], paths: Sequence[Path], *, workers: int) -> pd.DataFrame:
    """The five pooled measures, one row per system."""
    names = {system: LABEL_BY_SYSTEM.get(system, system) for system in systems}
    replaced = replaced_spans.load_many(paths, workers=workers)
    spans = kind_scope.restrict_spans(replaced.spans, SCOPE_KINDS, per_scrubber=True)
    gold = replaced_spans.load_gold(EVAL_BENCHMARK_NAMES)
    outcomes = surrogate_outcomes.build(spans, gold, kinds=KINDS, order=list(systems), names=names)
    own, summary = {}, {}
    for system in systems:
        kinds = tuple(k for k in radar_conditioning.PROFILE_KINDS if k in kind_scope.claimed_scope(system, SCOPE_KINDS))
        conditioning = radar_conditioning.build(
            own_rows(spans, system),
            own_rows(replaced.profiles, system),
            scrubber=system,
            kinds=kinds,
            benchmarks=EVAL_BENCHMARK_NAMES,
            name=names[system],
            workers=workers,
            cache_dir=replaced_spans.CACHE_DIR / "conditioning",
            merge_near_copies=True,
        )
        own[system], summary[system] = conditioning.own, conditioning.summary
    pooled = radar_checkpoints.conditioning_rows(own, label=radar_conditioning.ALL_KINDS)
    results = kind_scope.restrict_results_to_claimed(bench.evaluate_or_load_many(paths, workers=workers), SCOPE_KINDS)
    gold_counts = {
        b: kind_scope.restrict_gold_counters(variety.gold_counters_or_load(b), KINDS).values
        for b in EVAL_BENCHMARK_NAMES
    }
    ranks = value_ranks.build(
        results, gold_counts, kinds=KINDS, order=list(systems), names=names, top=value_ranks.TOP_RANKS
    )
    cells = value_ranks.drawn(ranks.cells)
    cells = cells[cells[value_ranks.LABEL].eq(value_ranks.ALL_KINDS)].set_index(value_ranks.SCRUBBER)
    table = (
        pd.DataFrame(
            {
                "valid": outcomes.pooled[surrogate_outcomes.VALID],
                "from_profile": radar_checkpoints.conditioning_rows(summary, label=radar_conditioning.ALL_KINDS)[
                    FROM_PROFILE
                ],
                "unrelated": pooled[radar_conditioning.UNRELATED],
                "top100_share": cells["top100_share"],
                "distinct_per_span": cells[value_ranks.DISTINCT] / cells[value_ranks.TOTAL],
            }
        )
        .loc[list(systems)]
        .astype(float)
    )
    return table.rename(index=names, columns=COLUMNS)


@app.command()
def main(
    system: Annotated[list[str], typer.Option(help="Scrub tags to compare.")],
    workers: Annotated[int, typer.Option(help="Worker processes.")] = 8,
    out_dir: Annotated[Path, typer.Option(help="Where the table goes.")] = OUT_DIR,
) -> None:
    """Write the pooled replacement-quality table for the given runs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    table = quality(system, system_files(system), workers=workers)
    path = out_dir / "pool_quality.csv"
    table.to_csv(path)
    typer.echo(table.round(3).to_string())
    typer.echo(str(path.resolve()))


if __name__ == "__main__":
    app()
