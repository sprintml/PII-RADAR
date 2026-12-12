"""Write the subset of a synth-profile build passing every rule in
`src/edit_regen/datagen/synth_profiles/quality_filter.py`, through the build's own `ShardWriter` (schema-identical
output); `--verdicts` must come from `python -m src.edit_regen.datagen.commands.pii_quality validate`.

    python -m src.edit_regen.datagen.commands.filter_synth_profiles \\
        --root /data2/bartekmarek/PII_screp/synth_profiles_regen \\
        --verdicts /data2/bartekmarek/PII_screp/quality/synth_profiles_regen \\
        --out /storage4/multimodal_memorization/ReGen/profiles
"""

from __future__ import annotations

import json
import multiprocessing as mp
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import typer

from src.edit_regen.datagen.synth_profiles.quality_filter import (
    authority_tally,
    dedupe_rows,
    filter_rules,
    load_flagged_record_ids,
    merge_tallies,
    provenance_tally,
    rejection_reason,
)
from src.edit_regen.datagen.synth_profiles.writer import PARQUET_DIR, ShardWriter, write_manifest

app = typer.Typer(add_completion=False)

MANIFEST_NAME = "manifest.json"
SOURCES_NAME = "pii_sources.json"
REPORT_NAME = "report.json"

# Set once per worker so the (possibly large) flagged-id set is inherited rather than pickled per job.
_STATE: dict[str, object] = {}


_WRITERS: list[ShardWriter] = []


def _close_writer(index: int) -> None:
    _WRITERS[index].close()


def _init_worker(flagged: frozenset[str]) -> None:
    _STATE["flagged"] = flagged


def _filter_shard(path: str) -> tuple[list[dict[str, object]], Counter[str], int]:
    flagged: frozenset[str] = _STATE["flagged"]  # type: ignore[assignment]
    rows = pq.read_table(path).to_pylist()
    kept: list[dict[str, object]] = []
    reasons: Counter[str] = Counter()
    for row in rows:
        reason = rejection_reason(row, flagged)
        if reason is None:
            row["provenance"] = dict(row["provenance"])
            kept.append(row)
        else:
            reasons[reason] += 1
    return kept, reasons, len(rows)


def _source_status_counts(verdict_dir: Path) -> dict[str, int] | None:
    report = verdict_dir / REPORT_NAME
    if not report.exists():
        return None
    return json.loads(report.read_text(encoding="utf-8")).get("status_counts")


@app.command()
def main(
    root: Path = typer.Option(
        ..., help="Build root holding parquet/, jsonl/ and manifest.json."
    ),
    verdicts: Path = typer.Option(
        ..., help="Quality directory with verdicts.shard-*.jsonl for this build."
    ),
    out: Path = typer.Option(
        ..., help="Where the filtered set is written (parquet/, jsonl/, manifest)."
    ),
    dataset: str = typer.Option(
        "synth_profiles_regen", help="Dataset id the verdicts were graded under."
    ),
    num_shards: int = typer.Option(16, help="Output shards."),
    workers: int = typer.Option(
        32, help="Processes for reading and filtering input shards."
    ),
    write_workers: int = typer.Option(
        4, help="Forked processes writing output shards; each grows by ~11 GB of private memory on a 7M-row set."
    ),
) -> None:
    """Keep only records every checkable field of which is verified and authority-backed."""
    source_manifest = json.loads((root / MANIFEST_NAME).read_text(encoding="utf-8"))
    flagged = load_flagged_record_ids(verdicts, dataset=dataset, workers=workers)
    typer.echo(
        f"{len(flagged):,} records flagged INVALID/SUSPECT by the independent grade"
    )

    shard_paths = sorted(str(path) for path in (root / PARQUET_DIR).glob("*.parquet"))
    if not shard_paths:
        raise typer.BadParameter(f"no parquet shards under {root / PARQUET_DIR}")

    kept: list[dict[str, object]] = []
    reasons: Counter[str] = Counter()
    n_input = 0
    with mp.Pool(workers, initializer=_init_worker, initargs=(flagged,)) as pool:
        for shard_kept, shard_reasons, shard_n in pool.imap_unordered(
            _filter_shard, shard_paths
        ):
            kept.extend(shard_kept)
            reasons.update(shard_reasons)
            n_input += shard_n
    # Sorting by id makes the shard layout a function of the content, not of worker scheduling.
    kept.sort(key=lambda row: str(row["profile_id"]))
    kept, duplicate_reasons = dedupe_rows(kept)
    reasons.update(duplicate_reasons)
    typer.echo(
        f"kept {len(kept):,} of {n_input:,} records ({len(kept) / max(n_input, 1):.2%})"
    )

    writers = [
        ShardWriter(out, index, num_shards=num_shards) for index in range(num_shards)
    ]
    for position, row in enumerate(kept):
        writers[position % num_shards].add(row)
    # Writing parquet plus gzip jsonl for ~450k rows takes minutes per shard; the forked workers see the
    # filled writers through copy-on-write, so nothing is pickled. Few of them: touching the rows copies
    # pages, and 16 writers on a 7M-row set once pushed the node into the OOM killer.
    _WRITERS.extend(writers)
    with mp.get_context("fork").Pool(min(write_workers, num_shards)) as pool:
        pool.map(_close_writer, range(num_shards))

    tally = merge_tallies([provenance_tally(kept)])
    manifest = {
        "dataset": f"{dataset}_hq",
        "source_root": str(root),
        "source_manifest": {
            key: source_manifest.get(key)
            for key in (
                "seed",
                "reference_date",
                "data_universe",
                "n_records",
                "num_shards",
                "pack_dir",
            )
        },
        "source_status_counts": _source_status_counts(verdicts),
        "verdict_dir": str(verdicts),
        "filter_rules": filter_rules(),
        "n_input": n_input,
        "n_flagged": len(flagged),
        "n_kept": len(kept),
        "kept_share": len(kept) / max(n_input, 1),
        "num_shards": num_shards,
        "count_by_region": dict(
            sorted(Counter(str(row["region"]) for row in kept).items())
        ),
        "count_by_tier": dict(
            sorted(Counter(str(row["tier"]) for row in kept).items())
        ),
        "count_by_language": dict(
            sorted(Counter(str(row["language"]) for row in kept).items())
        ),
        "dropped_by_reason": dict(reasons.most_common()),
        "provenance_authority_by_field": authority_tally(tally),
    }
    write_manifest(out / MANIFEST_NAME, manifest)
    write_manifest(
        out / SOURCES_NAME,
        {
            "n_records": len(kept),
            "provenance_by_field": {
                name: dict(counter.most_common()) for name, counter in tally.items()
            },
            "authority_by_field": authority_tally(tally),
        },
    )
    typer.echo(f"wrote {num_shards} shards to {out}")
    typer.echo(f"  by region: {manifest['count_by_region']}")
    typer.echo(f"  dropped: {manifest['dropped_by_reason']}")


if __name__ == "__main__":
    app()
