"""Mask a rewriter's edits in its source text: every region the rewriter changed becomes `[MASKED]`.

    python -m src.detection_bench.commands.mask_rewriter_edits \\
        --input data/detection_bench/scrubbed/external/nemotron_english.privasis_cleaner.jsonl \\
        --input data/detection_bench/scrubbed/external/nemotron_english.privasis_cleaner_4b.jsonl

Each input `<split>.<scrubber>.jsonl` gets a twin `<split>.<scrubber>_masked.jsonl` beside it: the same records, with
`scrubbed_text` rebuilt from `text` by `src.detection_bench.benchmarks.edit_masks` and one `[start, end)` source interval per mask in
`masked_spans`. Anonymizer uses full replayed operation spans; other outputs use gold-blind alignment expanded to word pieces.
Evidence provenance is saved alongside the masks. A per-file summary is printed as JSON.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import typer

from src.detection_bench.benchmarks.edit_masks import MASK, mask_record, masked_scrubber_name
from src.detection_bench.common.paths import split_scrubbed_stem
from src.detection_bench.common.scrubber_names import is_rewrite_scrubber

app = typer.Typer(add_completion=False)


def input_parts(input_path: Path) -> tuple[str, str, str]:
    """Split normal and `<split>.<scrubber>.<n>-of-<total>.jsonl` input names."""
    shard = re.search(r"\.\d+-of-\d+$", input_path.stem)
    if shard:
        split, scrubber = input_path.stem[:shard.start()].rsplit(".", 1)
        return split, scrubber, shard.group()
    split, scrubber = split_scrubbed_stem(input_path)
    return split, scrubber, ""


def masked_output(input_path: Path) -> Path:
    """`<split>.<scrubber>.jsonl` -> `<split>.<scrubber>_masked.jsonl`, beside the input."""
    split, scrubber, shard = input_parts(input_path)
    return input_path.with_name(f"{split}.{masked_scrubber_name(scrubber)}{shard}.jsonl")


def mask_file(input_path: Path, destination: Path) -> dict[str, object]:
    """Write the masked twin of one rewriter output and return its summary counts."""
    _, scrubber, _ = input_parts(input_path)
    counts: Counter[str] = Counter()
    evidence: Counter[str] = Counter()
    temporary = destination.with_suffix(".jsonl.partial")
    with input_path.open(encoding="utf-8") as source, temporary.open("w", encoding="utf-8") as sink:
        for line in source:
            if not line.strip():
                continue
            record = json.loads(line)
            masked, edits = mask_record(record, scrubber)
            sink.write(json.dumps(masked, ensure_ascii=False) + "\n")
            text, output = str(record["text"]), str(record["scrubbed_text"])
            regions = masked["masked_spans"]
            masked_chars = sum(end - start for start, end in regions)
            evidence[edits.evidence] += 1
            counts.update(
                records=1,
                unchanged_outputs=int(text == output),
                empty_outputs=int(not output.strip()),
                # Repetition loops: the alignment matches stray function words of the source against the loop,
                # so the lost tail comes out as many masks between kept `the`/`a` rather than one.
                overlong_outputs=int(len(output) > 2 * len(text)),
                masked_records=int(bool(regions)),
                masks=len(regions),
                masked_chars=masked_chars,
                source_chars=len(text),
                mostly_masked_records=int(2 * masked_chars > len(text)),
                dropped_inserted_tokens=edits.inserted_tokens,
                # A literal mask already in the source would be indistinguishable from a new one in the text;
                # `masked_spans` stays exact either way.
                sources_holding_mask=int(MASK in text),
            )
    temporary.replace(destination)
    return {"input": str(input_path), "output": str(destination), **counts,
            "masked_char_share": counts["masked_chars"] / counts["source_chars"] if counts["source_chars"] else None,
            "evidence": dict(evidence)}


@app.command()
def main(
    inputs: list[Path] = typer.Option(..., "--input", help="A rewriter's scrubbed JSONL; repeat for several files."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Rebuild an existing twin instead of skipping it."),
) -> None:
    """Write `<split>.<scrubber>_masked.jsonl` beside every input."""
    for input_path in inputs:
        _, scrubber, _ = input_parts(input_path)
        if not is_rewrite_scrubber(scrubber):
            raise typer.BadParameter(f"{scrubber} is not a rewriter; its masks need no reconstruction")
        destination = masked_output(input_path)
        if destination.exists() and not overwrite:
            typer.echo(f"{destination} exists; pass --overwrite to rebuild")
            continue
        typer.echo(json.dumps(mask_file(input_path, destination)))


if __name__ == "__main__":
    app()
