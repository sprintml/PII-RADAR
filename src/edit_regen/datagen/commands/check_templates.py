"""Verify a built template dataset: placeholder/value invariants at every span, unique ids, manifest counts.

Two leak reports never fail the check:
- a masked value standing verbatim elsewhere as a whole word;
- per number type, masked values whose other spelling still stands unmasked (`respelling_hits`, the v3 search).
  Expect ~0 from v3 on.

    python -m src.edit_regen.datagen.commands.check_templates --source openpii \
        --out-root /storage4/scronion/dataset_templates_v3
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import typer

from src.edit_regen.datagen.common.paths import TEMPLATES_ROOT
from src.edit_regen.datagen.synth_profiles.writer import PARQUET_DIR
from src.edit_regen.datagen.templates.export import (
    MANIFEST_NAME,
    UNVERSIONED_MANIFEST_VERSION,
    arrow_schema,
    built_version,
    source_dir,
)
from src.edit_regen.datagen.templates.multi_person import SOURCE_MULTI_PERSON, appears, multi_person_arrow_schema
from src.edit_regen.datagen.templates.privasis import MATCH_FOLD, respelling_hits
from src.edit_regen.datagen.templates.types import RESPELLED_PLACEHOLDER_TYPES, placeholder

app = typer.Typer(add_completion=False)


@app.command()
def main(
    source: str = typer.Option(..., "--source", help="openpii, privasis or multi_person."),
    out_root: Path = typer.Option(TEMPLATES_ROOT, "--out-root"),
    max_errors: int = typer.Option(20, "--max-errors", help="Stop after this many reported problems."),
) -> None:
    """Stream every shard and report the first invariant violations."""
    out_dir = source_dir(out_root, source)
    paths = sorted((out_dir / PARQUET_DIR).glob("*.parquet"))
    if not paths:
        raise typer.BadParameter(f"no parquet shards under {out_dir}")
    version = built_version(out_dir) or UNVERSIONED_MANIFEST_VERSION
    expected_schema = multi_person_arrow_schema() if source == SOURCE_MULTI_PERSON else arrow_schema(version)
    errors: list[str] = []
    seen_ids: set[str] = set()
    n_rows = 0
    count_by_type: Counter[str] = Counter()
    n_flagged = 0
    # Upstream annotates some mentions only; a surviving value string is reported, not failed.
    survivors: list[str] = []
    respelled_checked: Counter[str] = Counter()
    respelled_survivors: Counter[str] = Counter()
    respelled_examples: list[str] = []

    def problem(message: str) -> None:
        errors.append(message)
        if len(errors) >= max_errors:
            for line in errors:
                typer.echo(line)
            raise typer.Exit(code=1)

    for path in paths:
        parquet_file = pq.ParquetFile(path)
        if not parquet_file.schema_arrow.equals(expected_schema):
            problem(f"{path.name}: schema differs from the {source} schema")
        for batch in parquet_file.iter_batches(batch_size=2_000):
            for row in batch.to_pylist():
                n_rows += 1
                template = row["template"]
                if row["source_id"] in seen_ids:
                    problem(f"{path.name} row {row['row_idx']}: duplicate source_id {row['source_id']}")
                seen_ids.add(row["source_id"])
                n_flagged += int(row["possible_leak"])
                view = template.translate(MATCH_FOLD)
                respelled_seen: set[tuple[str, str]] = set()
                for span in row["spans"]:
                    count_by_type[span["type"]] += 1
                    if template[span["start"]:span["end"]] != placeholder(span["type"]):
                        problem(f"{path.name} row {row['row_idx']}: span {span} is not a placeholder in the template")
                    if not row["possible_leak"] and len(span["value"]) >= 4 and appears(span["value"], template):
                        survivors.append(f"{path.name} row {row['row_idx']}: masked value {span['value']!r} survives")
                    pair = (span["type"], span["value"])
                    if span["type"] in RESPELLED_PLACEHOLDER_TYPES and pair not in respelled_seen:
                        respelled_seen.add(pair)
                        respelled_checked[span["type"]] += 1
                        hits = respelling_hits(view, span["value"], span["type"], [])
                        if hits:
                            respelled_survivors[span["type"]] += 1
                            if len(respelled_examples) < max_errors:
                                start, end = hits[0]
                                respelled_examples.append(f"{path.name} row {row['row_idx']}: {span['type']} "
                                                          f"{span['value']!r} also stands as {template[start:end]!r}")
                for kept in row["kept_pii"]:
                    if template[kept["start"]:kept["end"]] != kept["value"]:
                        problem(f"{path.name} row {row['row_idx']}: kept span {kept} does not match the template")
                if row["n_masked"] != len(row["spans"]):
                    problem(f"{path.name} row {row['row_idx']}: n_masked {row['n_masked']} != {len(row['spans'])}")
    manifest_path = out_dir / MANIFEST_NAME
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["n_rows"] != n_rows:
            problem(f"manifest n_rows {manifest['n_rows']} != {n_rows} rows on disk")
        if manifest["count_by_type"] != dict(sorted(count_by_type.items())):
            problem("manifest count_by_type differs from the shards")
    for line in errors:
        typer.echo(line)
    for line in survivors[:max_errors]:
        typer.echo(line)
    typer.echo(f"{source}: {n_rows:,} rows in {len(paths)} shards, {n_flagged:,} flagged possible_leak, "
               f"{len(survivors):,} spans whose value survives elsewhere in the template")
    for type_name, count in sorted(count_by_type.items()):
        typer.echo(f"  {type_name:<20} {count:>10,}")
    for line in respelled_examples:
        typer.echo(line)
    typer.echo("masked numbers (distinct per row) whose other spelling stands unmasked in the template:")
    for type_name in sorted(respelled_checked):
        typer.echo(f"  {type_name:<20} {respelled_survivors[type_name]:>8,} of {respelled_checked[type_name]:>10,}")
    if errors:
        raise typer.Exit(code=1)
    typer.echo("all invariants hold")


if __name__ == "__main__":
    app()
