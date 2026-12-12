"""Write one of the two random-miss controls of the Long Stories (Short) stories: the original stories with their
profile values replaced at random, leaving as many whole as PII-RADAR did (see
`src/edit_regen/datagen/story_eval/random_miss_controls.py`).

Writes `data/scrubbed/external/long_stories_english.<tag>.jsonl`.

    .venv/bin/python -m src.edit_regen.datagen.commands.build_story_random_miss_controls --variant faker
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from src.edit_regen.datagen.common.jsonl import write_jsonl
from src.edit_regen.datagen.story_eval.radar_controls import STORIES_DIR, STORY_PROFILES, control_file, load_radar_stories
from src.edit_regen.datagen.story_eval.random_miss_controls import TAG_BY_VARIANT, build_random_miss_control

app = typer.Typer(add_completion=False)


@app.command()
def main(
    variant: Annotated[str, typer.Option(help=f"One of {sorted(TAG_BY_VARIANT)}.")],
    seed: Annotated[int, typer.Option(help="Seed for the missed stories, Faker and the donor draws.")] = 20261107,
    stories_dir: Annotated[Path, typer.Option(help="Where PII-RADAR's story file is read.")] = STORIES_DIR,
    out_dir: Annotated[Path, typer.Option(help="Where the control file is written.")] = STORIES_DIR,
    story_profiles_path: Annotated[
        Path, typer.Option("--story-profiles", help="The contact profiles the stories were filled from.")
    ] = STORY_PROFILES,
) -> None:
    """Write one random-miss rewrite of the stories."""
    if variant not in TAG_BY_VARIANT:
        raise typer.BadParameter(f"variant must be one of {sorted(TAG_BY_VARIANT)}")
    output = control_file(out_dir, TAG_BY_VARIANT[variant])
    if output.exists():
        raise typer.BadParameter(f"{output} exists; delete it first to rebuild")
    stories = load_radar_stories(stories_dir, story_profiles_path)
    rows, missed_by_radar, left = build_random_miss_control(variant, stories, seed=seed)
    write_jsonl(rows, output)
    typer.echo(f"stories {len(rows)}; whole values PII-RADAR left, by type: {missed_by_radar}")
    typer.echo(f"whole values left in this rewrite, by type: {dict(left)}")
    typer.echo(str(output.resolve()))


if __name__ == "__main__":
    app()
