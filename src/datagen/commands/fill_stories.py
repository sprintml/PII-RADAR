"""Fill bracket-placeholder story templates with contact-profile PII and pronouns.

Long Stories (Short), the stories of the leakage / extraction evaluations, is `all_stories.txt` filled from the
Nemotron profiles with `--unique-templates` (22,646 stories, one per template).
"""

import json
from pathlib import Path

import typer

from src.datagen.openpii_corpus.contact_profiles import profiles_by_user_id
from src.datagen.openpii_corpus.story_fill import fill_stories, load_templates

app = typer.Typer(add_completion=False)


@app.command()
def main(
    stories: list[Path] = typer.Option(..., "--stories", help="Template txt files, one per line (repeatable)."),
    profiles: Path = typer.Option(..., "--profiles", help="Contact-profiles JSONL or `user_id -> profile` JSON map."),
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
