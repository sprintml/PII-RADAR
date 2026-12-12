"""Fill bracket-placeholder story templates with contact-profile PII and pronouns.

    DATA=/home/bartekmarek/projects/pii_masker/data   # common.paths.DATA_DIR
    uv run python -m src.edit_regen.datagen.commands.fill_stories --stories $DATA/ours/all_stories.txt \\
        --profiles $DATA/profiles/openpii_english.jsonl --output $DATA/ours/external/openpii_english.json
    # Long Stories (Short), the stories of the leakage / extraction evaluations (22,646, one per template), from
    # pii_masker's profiles of it (built from Nemotron-PII; build_long_stories.bash writes its own copy):
    uv run python -m src.edit_regen.datagen.commands.fill_stories --stories $DATA/ours/all_stories.txt \\
        --profiles $DATA/profiles/nemotron_english.jsonl --output $DATA/ours/external/long_stories_english.json \\
        --unique-templates
"""

from __future__ import annotations

import json
from pathlib import Path

import typer

from src.edit_regen.datagen.openpii_corpus.contact_profiles import profiles_by_user_id
from src.edit_regen.datagen.openpii_corpus.story_fill import fill_stories, load_templates

app = typer.Typer(add_completion=False)


@app.command()
def main(
    stories: list[Path] = typer.Option(..., "--stories", help="Template txt files, one template per line (repeatable)."),
    profiles: Path = typer.Option(..., "--profiles", help="Contact-profiles JSONL or a `user_id -> profile` JSON mapping."),
    output: Path = typer.Option(..., "--output", help="JSON list of {user_id, template, text} records."),
    unique_templates: bool = typer.Option(
        False, "--unique-templates", help="Keep one story per template: drop the surplus profiles instead of cycling."
    ),
) -> None:
    """Assign one template per profile, cycling templates when there are fewer than profiles."""
    templates, dropped = load_templates(stories)
    typer.echo(f"Loaded {len(templates)} unique valid templates ({dropped} dropped)")
    if not templates:
        raise typer.BadParameter(f"No valid templates found in {stories}")
    users = profiles_by_user_id(profiles)
    if len(templates) < len(users):
        surplus = len(users) - len(templates)
        fate = f"Dropping the last {surplus} profiles." if unique_templates else "Cycling templates."
        typer.echo(f"Not enough templates for {len(users)} users. {fate}")
    records = fill_stories(templates, users, unique_templates=unique_templates)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(records, handle, indent=4, ensure_ascii=False)
    typer.echo(f"Wrote {len(records)} filled stories to {output}")


if __name__ == "__main__":
    app()
