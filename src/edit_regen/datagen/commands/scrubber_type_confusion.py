"""How often a masking tool gives the right type to story values that PII-RADAR detected.

For each Long Stories (Short) story, every place a profile value (name, e-mail, phone, card number, IP address) sits in
the original story is a span. A value counts as detected by PII-RADAR when it no longer appears anywhere in
PII-RADAR's output; only spans of detected values are counted. Each span gets the label of the tool's mask that covers
most of it, or "missed" when no mask covers it.

Writes, to `<--output-dir>/<scrubber>/` (default `common.paths.EVAL_DIR / "scrubber_type_confusion"`): a CSV and a markdown table of counts (one row per true
type, one column per label, plus accuracy), and a table and heatmap of percentages (each true type adds up to 100%).

    .venv/bin/python -m src.edit_regen.datagen.commands.scrubber_type_confusion --scrubber privacy_filter
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from src.edit_regen.datagen.common.plot_utils import FANCY_NAMES
from src.edit_regen.datagen.story_eval.type_confusion import OUTPUT_DIR, RIGHT_LABEL_BY_SCRUBBER, write_confusion

app = typer.Typer(add_completion=False)


@app.command()
def main(
    scrubber: Annotated[str, typer.Option(help=f"One of {sorted(RIGHT_LABEL_BY_SCRUBBER)}.")],
    output_root: Annotated[
        Path, typer.Option("--output-dir", help="Root of the per-scrubber output directories.")
    ] = OUTPUT_DIR,
) -> None:
    """Write the confusion tables and heatmap of one tool."""
    if scrubber not in RIGHT_LABEL_BY_SCRUBBER:
        raise typer.BadParameter(f"scrubber must be one of {sorted(RIGHT_LABEL_BY_SCRUBBER)}")
    report = write_confusion(scrubber, output_root / scrubber, tool=FANCY_NAMES[scrubber])
    print(report.readable.to_string())
    print(report.matrix.round(1).to_string())
    print(f"column sums: {report.matrix.sum().round(6).to_dict()}")
    print(f"unaligned stories: {report.unaligned}")
    for path in report.paths:
        print(path.resolve())


if __name__ == "__main__":
    app()
