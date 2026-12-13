"""Split a scrubbed story corpus into its canaries and a corpus that plants them back in.

A story whose rewrite still carries one of the person's own values is a false negative of the scrubber. Two indented
JSON arrays are written per input, keyed like the filled story corpora with the story under `text`:
`<corpus>.<scrubber>.canaries.json` (those stories, whole and unscrubbed, with the values that survived) and
`<corpus>.<scrubber>.corpus.json` (every story, rewritten except at the canary rows: a drop-in for the corpus).
"""

from pathlib import Path

from src.datagen.common.env import load_project_env

load_project_env()

import typer  # noqa: E402

from src.datagen.common.paths import CANARIES_DIR, SCRUBBED_DIR  # noqa: E402
from src.datagen.story_eval import canaries  # noqa: E402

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
        typer.echo(f"{report['corpus']}.{report['scrubber']}: {report['canaries']} canaries of {report['records']} "
                   f"stories ({report['canary_rate']:.3%}), leaked fields {report['leaked_field_counts']}")
        if report["missing_profiles"]:
            typer.echo(f"  {report['missing_profiles']} stories had no profile and stayed rewritten")
        typer.echo(f"  {report['canary_path']}\n  {report['corpus_path']}")


if __name__ == "__main__":
    app()
