"""Label each story template in `all_stories.txt` with the language model that wrote it.

The model is not stored with the stories. The file holds one block of stories per model, in the order GPT, Claude, Qwen,
matching the three generation prompts (GPT 500-700 words, Claude 300-450, Qwen never opens with [NAME]). A text
classifier on the stories' words (5 folds) puts all 22,646 stories in the block they sit in (checked on 2026-11-06).
The output's `template` column equals the `template` field of every filled-story corpus, so it joins on it.
"""

from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from src.datagen.common.paths import DATA_DIR
from src.datagen.openpii_corpus.story_fill import load_templates

STORIES_PATH = DATA_DIR / "ours" / "all_stories.txt"
OUTPUT_PATH = DATA_DIR / "ours" / "all_stories_models.csv"
EXPECTED_STORIES = 22_646
# Per block: index of its first story among the kept stories, the model, and the first words of that story, which make
# the script stop if the story file is edited or reordered.
BLOCKS = (
    (0, "GPT-5.6-luna", "[NAME] entered the wheat field just after sunrise"),
    (10_177, "Claude Sonnet 5", "[NAME] arrived at the observation ring"),
    (20_609, "Qwen3.5-122B-A10B", "Beneath the swaying emerald canopies of the kelp forest"),
)

app = typer.Typer(add_completion=False)


def model_of(index: int) -> str:
    """The model whose block holds the story at `index` among the kept stories."""
    return next(model for start, model, _ in reversed(BLOCKS) if index >= start)


@app.command()
def main(
    stories: Annotated[Path, typer.Option(help="Story template file, one story per line.")] = STORIES_PATH,
    output: Annotated[Path, typer.Option(help="CSV with one row per kept story and its model.")] = OUTPUT_PATH,
) -> None:
    """Write the story-to-model table and print the number of stories and mean length per model."""
    templates, dropped = load_templates([stories])
    if len(templates) != EXPECTED_STORIES:
        raise ValueError(f"{stories} has {len(templates)} kept stories, not {EXPECTED_STORIES}: the blocks do not fit")
    for start, model, opening in BLOCKS:
        if not templates[start].startswith(opening):
            raise ValueError(f"Story {start} should be the first {model} story and start with {opening!r}")
    # The loader keeps the first copy of a repeated line; reading the lines backwards lets the first line number win.
    lines = stories.read_text(encoding="utf-8").splitlines()
    line_number_by_story = {line.strip(): number for number, line in reversed(list(enumerate(lines, start=1)))}
    table = pd.DataFrame([
        {
            "story_index": index,
            "line_number": line_number_by_story[template],
            "model": model_of(index),
            "words": len(template.split()),
            "template": template,
        }
        for index, template in enumerate(templates)
    ])
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)
    summary = table.groupby("model", sort=False).agg(stories=("words", "size"), mean_words=("words", "mean"))
    typer.echo(f"Kept {len(table)} stories ({dropped} invalid or repeated lines dropped). Per model:")
    typer.echo(summary.round(0).astype(int).to_string())
    typer.echo(f"Wrote {output}")


if __name__ == "__main__":
    app()
