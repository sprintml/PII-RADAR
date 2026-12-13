"""Write the cleaned, verified subset of the Mockaroo profiles as parquet + jsonl.gz; each worker takes one verdict
shard and re-reads its CSV rows, which line up because the grader shards by row index modulo `num_shards`."""

import csv
import gzip
import json
import multiprocessing as mp
import re
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import typer

from src.datagen.pii_quality.adapters.base import in_shard
from src.datagen.pii_quality.adapters.mockaroo import DEFAULT_MOCKAROO_PATH
from src.datagen.pii_quality.datasets import VERDICT_GLOB
from src.datagen.pii_quality.mockaroo_export import (
    DATASET, OUTPUT_ID_FIELD, OUTPUT_MISSES_FIELD, OUTPUT_NULLED_FIELD, OUTPUT_REGION_FIELD, dedupe, export_row,
    export_rules, load_statuses,
)

app = typer.Typer(add_completion=False)
SHARD_RE = re.compile(r"verdicts\.shard-(\d+)-of-(\d+)\.jsonl")
LIST_FIELDS = frozenset({OUTPUT_NULLED_FIELD, OUTPUT_MISSES_FIELD})


def _export_shard(args: tuple[str, str]) -> tuple[list[dict[str, object]], Counter[str], Counter[str], int]:
    """One verdict shard's kept rows, drop reasons, nulled-field counts and input row count."""
    csv_path, verdict_path = args
    match = SHARD_RE.fullmatch(Path(verdict_path).name)
    if match is None:
        raise ValueError(f"not a verdict shard: {verdict_path}")
    shard_index, num_shards = int(match.group(1)), int(match.group(2))
    statuses = load_statuses(Path(verdict_path))
    kept: list[dict[str, object]] = []
    reasons: Counter[str] = Counter()
    nulled: Counter[str] = Counter()
    n_rows = 0
    with Path(csv_path).open(encoding="utf-8", newline="") as handle:
        for _, row in in_shard(csv.DictReader(handle), num_shards=num_shards, shard_index=shard_index):
            n_rows += 1
            output, reason = export_row(row, statuses.get(row["row_id"], {}))
            if output is None:
                reasons[reason or "unknown"] += 1
                continue
            nulled.update(output[OUTPUT_NULLED_FIELD])  # type: ignore[arg-type]
            kept.append(output)
    return kept, reasons, nulled, n_rows


def _export_all(csv_path: Path, verdict_paths: list[str], workers: int) -> tuple[list, Counter[str], Counter[str], int]:
    """Every shard's kept rows in `profile_id` order, deduplicated, with the drop reasons, nulled-field counts and the
    number of input rows."""
    kept: list[dict[str, object]] = []
    reasons: Counter[str] = Counter()
    nulled: Counter[str] = Counter()
    n_input = 0
    with mp.Pool(min(workers, len(verdict_paths))) as pool:
        jobs = [(str(csv_path), path) for path in verdict_paths]
        for shard_kept, shard_reasons, shard_nulled, shard_n in pool.imap_unordered(_export_shard, jobs):
            kept.extend(shard_kept)
            reasons.update(shard_reasons)
            nulled.update(shard_nulled)
            n_input += shard_n
    kept.sort(key=lambda row: str(row[OUTPUT_ID_FIELD]))
    kept, duplicate_reasons = dedupe(kept)
    reasons.update(duplicate_reasons)
    return kept, reasons, nulled, n_input


def _write_shard(rows: list[dict[str, object]], out: Path, index: int, num_shards: int) -> None:
    stem = f"mockaroo-{index:05d}-of-{num_shards:05d}"
    (out / "parquet").mkdir(parents=True, exist_ok=True)
    (out / "jsonl").mkdir(parents=True, exist_ok=True)
    columns = {
        name: pa.array([row[name] for row in rows], type=pa.list_(pa.string()) if name in LIST_FIELDS else pa.string())
        for name in (list(rows[0]) if rows else [])
    }
    pq.write_table(pa.table(columns), out / "parquet" / f"{stem}.parquet", compression="zstd")
    with gzip.open(out / "jsonl" / f"{stem}.jsonl.gz", "wt", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


@app.command()
def main(
    csv_path: Path = typer.Option(DEFAULT_MOCKAROO_PATH, "--csv", help="The merged Mockaroo CSV."),
    verdicts: Path = typer.Option(..., help="Quality directory with verdicts.shard-*.jsonl for the CSV."),
    out: Path = typer.Option(..., help="Where parquet/, jsonl/ and manifest.json are written."),
    num_shards: int = typer.Option(16, help="Output shards."),
    workers: int = typer.Option(32, help="Processes; one verdict shard each."),
) -> None:
    """Keep the Mockaroo rows whose core fields verify; null the non-core fields that do not."""
    verdict_paths = sorted(str(path) for path in verdicts.glob(VERDICT_GLOB))
    if not verdict_paths:
        raise typer.BadParameter(f"no {VERDICT_GLOB} under {verdicts}")
    kept, reasons, nulled, n_input = _export_all(csv_path, verdict_paths, workers)
    typer.echo(f"kept {len(kept):,} of {n_input:,} rows ({len(kept) / max(n_input, 1):.2%})")
    out.mkdir(parents=True, exist_ok=True)
    for index in range(num_shards):
        _write_shard(kept[index::num_shards], out, index, num_shards)
    misses = Counter(name for row in kept for name in row[OUTPUT_MISSES_FIELD])  # type: ignore[union-attr]
    manifest = {
        "dataset": f"{DATASET}_hq",
        "source_csv": str(csv_path),
        "verdict_dir": str(verdicts),
        "rules": export_rules(),
        "n_input": n_input,
        "n_kept": len(kept),
        "kept_share": len(kept) / max(n_input, 1),
        "num_shards": num_shards,
        "dropped_by_reason": dict(reasons.most_common()),
        "nulled_by_field": dict(nulled.most_common()),
        "nulled_share_by_field": {name: count / max(len(kept), 1) for name, count in nulled.most_common()},
        "count_by_region": dict(Counter(str(row[OUTPUT_REGION_FIELD]) for row in kept).most_common()),
        "gazetteer_miss_by_field": dict(misses.most_common()),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    typer.echo(f"wrote {num_shards} shards to {out}")
    typer.echo(f"  dropped: {manifest['dropped_by_reason']}")
    typer.echo(f"  nulled: {manifest['nulled_by_field']}")


if __name__ == "__main__":
    app()
