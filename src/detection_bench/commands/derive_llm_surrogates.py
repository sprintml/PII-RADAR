"""Build a prompted LLM's surrogate twin from its masker output: `<split>.<tag>.jsonl` -> `<split>.<tag>_replace.jsonl`.

The masker file already holds everything the twin needs: the model's entity list (`llm_entities`, each with its
fictitious `replacement`) and the masked occurrences (`llm_spans`, `[start, end, entity_index]`). Every masked
span gets its entity's replacement; an empty or identical replacement leaves the original in place. The
`llm_replacements` ledger lists the changed spans in source order, and each row is checked to replay exactly
under the eval's own ledger alignment (`benchmarks.replacement._ledger_alignment`).

    python -m src.detection_bench.commands.derive_llm_surrogates --input data/detection_bench/scrubbed/spy_legal/documents.gemma4_e4b.jsonl
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterator, Mapping
from pathlib import Path

import typer

from src.detection_bench.benchmarks.replacement import _ledger_alignment
from src.detection_bench.common.paths import split_scrubbed_stem
from src.detection_bench.pii_detect.base import PLACEHOLDER_FORMAT
from src.detection_bench.pii_detect.prompted_llm import (
    ENTITIES_COLUMN,
    REPLACEMENTS_COLUMN,
    SPANS_COLUMN,
    Entity,
    MatchedSpan,
    apply_surrogates,
    ledger_json,
    mask_label,
)

app = typer.Typer(add_completion=False)

TWIN_SUFFIX = "_replace"
TEXT_COLUMN = "text"
SCRUBBED_COLUMN = "scrubbed_text"


class TwinError(ValueError):
    """A masker record whose spans do not reproduce its own masked text."""


def twin_name(scrubber: str) -> str:
    """`gemma4_e4b` -> `gemma4_e4b_replace`."""
    return f"{scrubber}{TWIN_SUFFIX}"


def default_output(input_path: Path) -> Path:
    split, scrubber = split_scrubbed_stem(input_path)
    return input_path.with_name(f"{split}.{twin_name(scrubber)}.jsonl")


def read_records(path: Path) -> Iterator[dict[str, object]]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def record_spans(record: Mapping[str, object]) -> tuple[tuple[Entity, ...], tuple[MatchedSpan, ...]]:
    """The record's entities and masked spans, labelled as the masker labelled them."""
    entities = tuple(
        Entity(item["text"], item["type"], item.get("replacement", ""))
        for item in json.loads(str(record[ENTITIES_COLUMN]))
    )
    spans = tuple(
        MatchedSpan(start, end, index, mask_label(entities[index].type))
        for start, end, index in json.loads(str(record[SPANS_COLUMN]))
    )
    return entities, spans


def remask(text: str, spans: tuple[MatchedSpan, ...]) -> str:
    """The masked text the spans imply; must equal the masker's `scrubbed_text`."""
    pieces: list[str] = []
    cursor = 0
    for span in sorted(spans, key=lambda s: s.start):
        pieces.append(text[cursor : span.start])
        pieces.append(PLACEHOLDER_FORMAT.format(pii_type=span.label))
        cursor = span.end
    pieces.append(text[cursor:])
    return "".join(pieces)


def twin_record(record: Mapping[str, object]) -> tuple[dict[str, object], int, str]:
    """The twin row, how many spans kept their original value, and the ledger-replay verdict."""
    text = str(record[TEXT_COLUMN])
    entities, spans = record_spans(record)
    if remask(text, spans) != record[SCRUBBED_COLUMN]:
        raise TwinError(f"spans of record {record.get('sample_id')!r} do not reproduce its masked text")
    surrogates = apply_surrogates(text, entities, spans)
    ledger = [dict(entry) for entry in surrogates.ledger]
    if not ledger:
        verdict = "unchanged" if surrogates.text == text else "missing_ledger"
    else:
        matches, failure = _ledger_alignment(text, surrogates.text, ledger)
        verdict = "verified" if len(matches) == 1 else failure or "ambiguous"
    row = {**record, SCRUBBED_COLUMN: surrogates.text, REPLACEMENTS_COLUMN: ledger_json(surrogates.ledger)}
    return row, surrogates.unchanged_spans, verdict


@app.command()
def main(
    input_path: Path = typer.Option(..., "--input", help="A prompted LLM's masker output (`<split>.<tag>.jsonl`)."),
    output: Path = typer.Option(None, "--output", help="Defaults to `<split>.<tag>_replace.jsonl` beside the input."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Rewrite an existing output instead of skipping."),
) -> None:
    """Swap each masked value for the model's own replacement and write the ledger-carrying twin."""
    destination = output or default_output(input_path)
    if destination.exists() and not overwrite:
        typer.echo(f"{destination} exists; pass --overwrite to rebuild")
        raise typer.Exit(0)
    verdicts: Counter[str] = Counter()
    written = replaced = kept = 0
    temporary = destination.with_suffix(".jsonl.partial")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            for record in read_records(input_path):
                row, unchanged, verdict = twin_record(record)
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                written += 1
                kept += unchanged
                replaced += len(json.loads(str(row[REPLACEMENTS_COLUMN])))
                verdicts[verdict] += 1
    except (TwinError, KeyError, ValueError) as error:
        temporary.unlink(missing_ok=True)
        raise typer.BadParameter(f"{input_path} record {written}: {error!r}") from error
    temporary.replace(destination)
    typer.echo(
        f"Wrote {written} records to {destination}: {replaced} spans replaced, {kept} left as they were; "
        f"ledger replay {dict(verdicts)}"
    )
    if verdicts["missing_ledger"] or verdicts["ledger_replay_mismatch"]:
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
