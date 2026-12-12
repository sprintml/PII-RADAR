"""Split a scrubbed story corpus into its canaries and a corpus that plants them back in.

    uv run python -m src.edit_regen.datagen.commands.build_story_canaries --corpus mockaroo_world --scrubber regen_text
    uv run python -m src.edit_regen.datagen.commands.build_story_canaries --path $DATA/scrubbed/external/mockaroo_world.regen_text.jsonl

A story whose rewrite still carries one of the person's own values is a false negative of the
scrubber. `src/edit_regen/datagen/story_eval/canaries.py` finds them by searching the profile the story was filled
from over the rewritten text, and writes two files per input into `$DATA/canaries/`
(`$DATA` is `common.paths.DATA_DIR`, pii_masker's data directory):

- `<corpus>.<scrubber>.canaries.json` -- those stories, whole and **unscrubbed**, with the values
  that survived and the rewrite they survived;
- `<corpus>.<scrubber>.corpus.json` -- every story in input order, rewritten except at the canary
  rows, which carry the original instead.

Both are indented JSON arrays keyed like the filled story corpora in `data/ours/external/`, with the
story under `text`, so the second file is a drop-in replacement for the corpus.
"""

from __future__ import annotations

from pathlib import Path

from src.edit_regen.datagen.common.env import load_project_env

load_project_env()

import typer

from src.edit_regen.datagen.common.paths import CANARIES_DIR, SCRUBBED_DIR
from src.edit_regen.datagen.story_eval import canaries

app = typer.Typer(add_completion=False)

DEFAULT_DIR = SCRUBBED_DIR / "external"


@app.command()
def main(
    path: list[Path] | None = typer.Option(None, "--path", help="Scrubbed story file (repeatable)."),
    corpus: str | None = typer.Option(None, "--corpus", help=f"Corpus split under {DEFAULT_DIR}/."),
    scrubber: str | None = typer.Option(None, "--scrubber", help="Scrubber tag, with --corpus."),
    out_dir: Path = typer.Option(CANARIES_DIR, "--out-dir", help="Where the two files are written."),
) -> None:
    """Build the canary file and the merged corpus for every named scrubbed story file."""
    paths = list(path or [])
    if corpus and scrubber:
        paths.append(DEFAULT_DIR / f"{corpus}.{scrubber}.jsonl")
    elif corpus or scrubber:
        raise typer.BadParameter("--corpus and --scrubber go together")
    if not paths:
        raise typer.BadParameter("give --path, or --corpus with --scrubber")
    for source in paths:
        if not source.exists():
            raise typer.BadParameter(f"no such scrubbed file: {source}")
        report = canaries.build(source, out_dir=out_dir)
        typer.echo(
            f"{report['corpus']}.{report['scrubber']}: {report['canaries']} canaries of "
            f"{report['records']} stories ({report['canary_rate']:.3%}), "
            f"leaked fields {report['leaked_field_counts']}"
        )
        if report["missing_profiles"]:
            typer.echo(f"  {report['missing_profiles']} stories had no profile and stayed rewritten")
        typer.echo(f"  {report['canary_path']}\n  {report['corpus_path']}")


if __name__ == "__main__":
    app()
