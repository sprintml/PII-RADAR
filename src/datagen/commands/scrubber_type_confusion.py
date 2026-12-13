"""How often a masking tool gives the right type to story values that PII-RADAR detected.

Every place a profile value sits in an original Long Stories (Short) story is a span; only values that no longer appear
anywhere in PII-RADAR's output count. Each span gets the label of the tool's mask covering most of it, or "missed".
Writes count and percentage tables (CSV, markdown) and a heatmap to `<--output-dir>/<scrubber>/`.
"""

from pathlib import Path
from typing import Annotated

import typer

from src.datagen.commands._cli import check_choice
from src.datagen.common.plot_utils import FANCY_NAMES
from src.datagen.story_eval.type_confusion import OUTPUT_DIR, RIGHT_LABEL_BY_SCRUBBER, write_confusion

app = typer.Typer(add_completion=False)


@app.command()
def main(
    scrubber: Annotated[str, typer.Option(help=f"One of {sorted(RIGHT_LABEL_BY_SCRUBBER)}.")],
    output_root: Annotated[
        Path, typer.Option("--output-dir", help="Root of the per-scrubber output directories.")
    ] = OUTPUT_DIR,
) -> None:
    """Write the confusion tables and heatmap of one tool."""
    check_choice(scrubber, sorted(RIGHT_LABEL_BY_SCRUBBER), "--scrubber")
    report = write_confusion(scrubber, output_root / scrubber, tool=FANCY_NAMES[scrubber])
    print(report.readable.to_string())
    print(report.matrix.round(1).to_string())
    print(f"column sums: {report.matrix.sum().round(6).to_dict()}")
    print(f"unaligned stories: {report.unaligned}")
    for path in report.paths:
        print(path.resolve())


if __name__ == "__main__":
    app()
