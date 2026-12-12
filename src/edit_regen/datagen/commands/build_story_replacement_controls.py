"""Write one of the replacement controls of the Long Stories (Short) stories: PII-RADAR's own rewrite with only the
values it wrote swapped (see `src/edit_regen/datagen/story_eval/replacement_controls.py` for the seven variants).

Writes `data/scrubbed/external/long_stories_english.<tag>.jsonl` with the same columns as PII-RADAR's file.

    .venv/bin/python -m src.edit_regen.datagen.commands.build_story_replacement_controls --variant faker
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from src.edit_regen.datagen.common.jsonl import write_jsonl
from src.edit_regen.datagen.story_eval.radar_controls import STORIES_DIR, STORY_PROFILES, control_file, load_radar_stories
from src.edit_regen.datagen.story_eval.replacement_controls import (
    MAX_MISSING_SHARE,
    SCRUBBER_BY_TYPE_ERROR_VARIANT,
    TAG_BY_VARIANT,
    build_replacement_control,
)
from src.edit_regen.datagen.story_eval.type_confusion import OUTPUT_DIR as CONFUSION_DIR

app = typer.Typer(add_completion=False)


@app.command()
def main(
    variant: Annotated[str, typer.Option(help=f"One of {sorted(TAG_BY_VARIANT)}.")],
    seed: Annotated[int, typer.Option(help="Seed for Faker and for the donor draws.")] = 20261106,
    stories_dir: Annotated[Path, typer.Option(help="Where PII-RADAR's story file is read.")] = STORIES_DIR,
    out_dir: Annotated[Path, typer.Option(help="Where the control file is written.")] = STORIES_DIR,
    story_profiles_path: Annotated[
        Path, typer.Option("--story-profiles", help="The contact profiles the stories were filled from.")
    ] = STORY_PROFILES,
    confusion_dir: Annotated[
        Path,
        typer.Option(help="Root of `scrubber_type_confusion` outputs (type-error variants read and write it)."),
    ] = CONFUSION_DIR,
) -> None:
    """Write one control rewrite of the stories."""
    if variant not in TAG_BY_VARIANT:
        raise typer.BadParameter(f"variant must be one of {sorted(TAG_BY_VARIANT)}")
    output = control_file(out_dir, TAG_BY_VARIANT[variant])
    if output.exists():
        raise typer.BadParameter(f"{output} exists; delete it first to rebuild")
    stories = load_radar_stories(stories_dir, story_profiles_path)
    rows, tally = build_replacement_control(variant, stories, seed=seed, confusion_dir=confusion_dir)
    if tally.missing > MAX_MISSING_SHARE * tally.typed:
        raise RuntimeError(f"{tally.missing} of {tally.typed} typed PII-RADAR values were not placed in its text")
    write_jsonl(rows, output)
    typer.echo(
        f"replaced spans by type: {dict(tally.counts)}; typed {tally.typed}; typed but not placed {tally.missing}; "
        f"values written in the text {tally.swaps}; left unswapped as ambiguous {tally.ambiguous}"
    )
    if variant in SCRUBBER_BY_TYPE_ERROR_VARIANT:
        drawn = pd.Series(tally.label_counts).unstack(fill_value=0)
        counts_path = confusion_dir / SCRUBBER_BY_TYPE_ERROR_VARIANT[variant] / "replacement_counts.csv"
        drawn.to_csv(counts_path)
        typer.echo(f"labels drawn per type (spans):\n{drawn.to_string()}\n{counts_path.resolve()}")
        typer.echo(
            f"labels drawn per type (% of spans):\n{(100 * drawn.div(drawn.sum(axis=1), axis=0)).round(2).to_string()}"
        )
        typer.echo(f"stories with one consistent donor: {tally.consistent_stories} of {len(stories.records)}")
    typer.echo(str(output.resolve()))


if __name__ == "__main__":
    app()
