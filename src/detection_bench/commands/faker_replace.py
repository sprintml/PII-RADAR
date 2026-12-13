"""Swap Faker surrogates in for a masker's `[MASKED_*]` tags, reusing its existing scrubbed output.

    uv run python -m src.detection_bench.commands.faker_replace \\
        --input data/detection_bench/scrubbed/external/mockaroo_world.presidio.jsonl \\
        --original data/detection_bench/ours/external/mockaroo_world.json

The original text is read from the scrubbed file itself when it carries a text column, so `--original`
is only needed for outputs written without one.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterator, Mapping
from pathlib import Path

import typer

from src.detection_bench.common.jsonl import read_jsonl, write_jsonl
from src.detection_bench.common.paths import split_scrubbed_stem
from src.detection_bench.faker_radar.categories import build_generator
from src.detection_bench.faker_radar.replace import (
    MaskAlignmentError,
    faker_scrubber_name,
    replace_records,
)

app = typer.Typer(add_completion=False)


def read_records(path: Path) -> Iterator[Mapping[str, object]]:
    """Records of a JSONL file or of a JSON list."""
    yield from read_jsonl(path) if path.suffix == ".jsonl" else json.loads(path.read_text(encoding="utf-8"))


def default_output(input_path: Path) -> Path:
    """`<split>.<scrubber>.jsonl` -> `<split>.<scrubber>_faker.jsonl`, alongside the input."""
    split, scrubber = split_scrubbed_stem(input_path)
    return input_path.with_name(f"{split}.{faker_scrubber_name(scrubber)}.jsonl")


@app.command()
def main(
    input_path: Path = typer.Option(..., "--input", help="A masker's scrubbed JSONL or JSON output."),
    output: Path = typer.Option(None, "--output", help="Defaults to `<split>.<scrubber>_faker.jsonl` beside the input."),
    original: Path = typer.Option(None, "--original", help="Corpus the file was scrubbed from, when it kept no text column."),
    text_column: str = typer.Option("text", "--text-column", help="Column holding the unscrubbed text."),
    locale: str = typer.Option("en_US", "--locale", help="Faker locale, as `run_scrub --locale`."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Rewrite an existing output instead of skipping."),
) -> None:
    """Replace every mask tag with a Faker surrogate of the same kind, one surrogate per hidden value."""
    destination = output or default_output(input_path)
    if destination.exists() and not overwrite:
        typer.echo(f"{destination} exists; pass --overwrite to rebuild")
        raise typer.Exit(0)
    records: Iterator[Mapping[str, object]] = read_records(input_path)
    if original is not None:
        texts = [str(record[text_column]) for record in read_records(original)]
        records = ({**record, text_column: text} for record, text in zip(records, texts))
    counts: Counter[str] = Counter()

    def rows() -> Iterator[Mapping[str, object]]:
        for record in replace_records(records, build_generator(locale=locale), text_column=text_column):
            counts.update(records=1, tags=len(json.loads(str(record["faker_replacements"]))))
            yield record

    try:
        write_jsonl(rows(), destination, atomic=True)
    except MaskAlignmentError as error:
        destination.with_name(destination.name + ".partial").unlink(missing_ok=True)
        raise typer.BadParameter(
            f"record {counts['records']} of {input_path} is not a masking of its original text ({error}); "
            "surrogates only apply to maskers, not to the rewriting scrubbers"
        ) from error
    typer.echo(f"Wrote {counts['records']} records ({counts['tags']} surrogates) to {destination}")


if __name__ == "__main__":
    app()
