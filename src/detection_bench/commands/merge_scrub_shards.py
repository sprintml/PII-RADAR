"""Concatenate the shard files of one sharded `run_scrub` run back into a single scrubbed file.

    python -m src.detection_bench.commands.merge_scrub_shards \\
        --shards-dir data/detection_bench/scrubbed/external/shards --split mockaroo_world --scrubber openpipe

`run_scrub --num-shards` shards contiguously, so index order restores the corpus order.
"""

from __future__ import annotations

import re
from pathlib import Path

import typer

app = typer.Typer(add_completion=False)

SHARD_STEM_RE = re.compile(r"^(?P<split>.+)\.(?P<scrubber>[^.]+)\.(?P<index>\d+)-of-(?P<total>\d+)$")


def shard_paths(shards_dir: Path, split: str, scrubber: str) -> list[Path]:
    """The run's shard files ordered by index, checked for a complete and consistent set."""
    found: dict[int, Path] = {}
    totals: set[int] = set()
    for path in shards_dir.glob(f"{split}.{scrubber}.*.jsonl"):
        match = SHARD_STEM_RE.match(path.stem)
        if match is None or match.group("split") != split or match.group("scrubber") != scrubber:
            continue
        found[int(match.group("index"))] = path
        totals.add(int(match.group("total")))
    if not found:
        raise typer.BadParameter(f"no {split}.{scrubber}.*-of-*.jsonl shards under {shards_dir}")
    if len(totals) != 1:
        raise typer.BadParameter(f"shards disagree on the shard count: {sorted(totals)}")
    (total,) = totals
    missing = sorted(set(range(total)) - set(found))
    if missing:
        raise typer.BadParameter(f"{len(missing)} of {total} shards missing: {missing}")
    return [found[index] for index in range(total)]


@app.command()
def main(
    shards_dir: Path = typer.Option(..., "--shards-dir", help="Directory holding the `<i>-of-<n>.jsonl` parts."),
    split: str = typer.Option(..., "--split", help="Corpus stem, e.g. `mockaroo_world`."),
    scrubber: str = typer.Option(..., "--scrubber", help="Detector name the shards were written under."),
    output: Path = typer.Option(None, "--output", help="Defaults to `<shards-dir>/../<split>.<scrubber>.jsonl`."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Rewrite an existing output instead of failing."),
) -> None:
    """Join every shard of one run, in index order, into the conventional scrubbed path."""
    parts = shard_paths(shards_dir, split, scrubber)
    destination = output or shards_dir.parent / f"{split}.{scrubber}.jsonl"
    if destination.exists() and not overwrite:
        raise typer.BadParameter(f"{destination} exists; pass --overwrite to rebuild")
    temporary = destination.with_suffix(".jsonl.partial")
    rows = 0
    with temporary.open("w", encoding="utf-8") as out:
        for part in parts:
            with part.open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        out.write(line if line.endswith("\n") else line + "\n")
                        rows += 1
    temporary.replace(destination)
    typer.echo(f"Merged {len(parts)} shards ({rows} records) into {destination}")


if __name__ == "__main__":
    app()
