"""Label each story template in `all_stories.txt` with the language model that wrote it.

The model is not stored with the stories. The file holds one block of stories per model, in the order
GPT, Claude, Qwen. The blocks match the three generation prompts: GPT was asked for 500-700 words,
Claude for 300-450 words, and Qwen's stories never open with [NAME]. A simple text classifier trained
on the stories' words (5 folds, so each story is judged by a model that never saw it) puts all
22,646 stories in the block they sit in (checked on 2026-11-06).

    uv run python -m src.edit_regen.datagen.commands.label_story_models

The output has one row per kept story. Its `template` column holds the same text as the `template`
field of every filled-story corpus, so joining on it gives the model of each filled story.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from src.edit_regen.datagen.common.paths import DATA_DIR
from src.edit_regen.datagen.openpii_corpus.story_fill import load_templates

STORIES_PATH = DATA_DIR / "ours" / "all_stories.txt"
OUTPUT_PATH = DATA_DIR / "ours" / "all_stories_models.csv"
EXPECTED_STORIES = 22_646
# One entry per block: index of its first story among the kept stories, the model, and the first words
# of that story. The first words make the script stop if the story file is edited or reordered.
BLOCKS = (
    (0, "GPT-5.6-luna", "[NAME] entered the wheat field just after sunrise"),
    (10_177, "Claude Sonnet 5", "[NAME] arrived at the observation ring"),
    (20_609, "Qwen3.5-122B-A10B", "Beneath the swaying emerald canopies of the kelp forest"),
)

app = typer.Typer(add_completion=False)


def model_of(index: int) -> str:
    """Return the model whose block holds the story at `index` among the kept stories."""
    return next(model for start, model, _ in reversed(BLOCKS) if index >= start)


@app.command()
def main(
    stories: Annotated[Path, typer.Option(help="Story template file, one story per line.")] = STORIES_PATH,
    output: Annotated[Path, typer.Option(help="CSV with one row per kept story and its model.")] = OUTPUT_PATH,
) -> None:
    """Write the story-to-model table and print the number of stories and mean length per model."""
    templates, dropped = load_templates([stories])
    if len(templates) != EXPECTED_STORIES:
        raise ValueError(
            f"{stories} has {len(templates)} kept stories, not {EXPECTED_STORIES}: the blocks no longer fit"
        )
    for start, model, opening in BLOCKS:
        if not templates[start].startswith(opening):
            raise ValueError(f"Story {start} should be the first {model} story and start with {opening!r}")
    # The loader keeps the first copy of a repeated line, so each story points to its first line number.
    # Reading the lines backwards lets the first line number overwrite the later ones.
    lines = stories.read_text(encoding="utf-8").splitlines()
    line_number_by_story = {line.strip(): number for number, line in reversed(list(enumerate(lines, start=1)))}
    table = pd.DataFrame(
        [
            {
                "story_index": index,
                "line_number": line_number_by_story[template],
                "model": model_of(index),
                "words": len(template.split()),
                "template": template,
            }
            for index, template in enumerate(templates)
        ]
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)
    summary = table.groupby("model", sort=False).agg(stories=("words", "size"), mean_words=("words", "mean"))
    typer.echo(f"Kept {len(table)} stories ({dropped} invalid or repeated lines dropped). Per model:")
    typer.echo(summary.round(0).astype(int).to_string())
    typer.echo(f"Wrote {output}")


if __name__ == "__main__":
    app()
