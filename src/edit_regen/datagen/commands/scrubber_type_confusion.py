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

from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Final

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import typer

from src.edit_regen.datagen.common.jsonl import read_jsonl
from src.edit_regen.datagen.common.paths import EVAL_DIR, SCRUBBED_DIR
from src.edit_regen.datagen.common.plot_utils import COUNT_CMAP, FANCY_NAMES, heatmap_figsize, setup_matplotlib
from src.edit_regen.datagen.openpii_corpus.profile_values import gt_occurrences, load_gt_by_user_id, mask_spans_in_filled, value_spans
from src.edit_regen.datagen.openpii_corpus.training_metadata import overlapping_pii_type

# regen_train port: pii_masker read these relative to its repo root; they now point at its data directory.
STORIES_DIR: Final = SCRUBBED_DIR / "external"
# pii_masker's files of the Long Stories (Short) corpus keep its stem there, `nemotron_english`.
STEM: Final = "nemotron_english"
RADAR_FILE: Final = STORIES_DIR / f"{STEM}.regen_new_better.jsonl"
OUTPUT_DIR: Final = EVAL_DIR / "scrubber_type_confusion"
MISSED: Final = "missed"
STORY_TYPES: Final = ("NAME", "EMAIL", "PHONE", "CREDIT_CARD", "IP")
# The right label of each tool for each story type. OPF's comes from the OPF paper. Piiranha has no IP address
# label, so no label it gives an IP address counts as right.
RIGHT_LABEL_BY_SCRUBBER: Final = MappingProxyType(
    {
        "privacy_filter": MappingProxyType(
            {
                "NAME": "PERSON",
                "EMAIL": "EMAIL_ADDRESS",
                "PHONE": "PHONE_NUMBER",
                "CREDIT_CARD": "ACCOUNT_NUMBER",
                "IP": "URL",
            }
        ),
        "piiranha": MappingProxyType(
            {"NAME": "PERSON", "EMAIL": "EMAIL_ADDRESS", "PHONE": "PHONE_NUMBER", "CREDIT_CARD": "CREDIT_CARD"}
        ),
        "presidio_t07": MappingProxyType(
            {
                "NAME": "PERSON",
                "EMAIL": "EMAIL_ADDRESS",
                "PHONE": "PHONE_NUMBER",
                "CREDIT_CARD": "CREDIT_CARD",
                "IP": "IP_ADDRESS",
            }
        ),
    }
)
READABLE_TYPE: Final = MappingProxyType(
    {"NAME": "name", "EMAIL": "email", "PHONE": "phone", "CREDIT_CARD": "credit card", "IP": "IP address"}
)
READABLE_LABEL: Final = MappingProxyType(
    {
        "PERSON": "person",
        "EMAIL_ADDRESS": "email address",
        "PHONE_NUMBER": "phone number",
        "CREDIT_CARD": "credit card",
        "ACCOUNT_NUMBER": "account number",
        "IP_ADDRESS": "IP address",
        "URL": "URL",
        "LOCATION": "location",
        "DATE_TIME": "date or time",
        "DATE_OF_BIRTH": "date of birth",
        "SECRET": "secret",
        "SSN": "social security number",
        "NATIONAL_ID": "national ID",
        "DRIVERS_LICENSE": "driver's license",
        "USERNAME": "username",
        "PASSWORD": "password",
        "NRP": "nationality, religion or politics",
        MISSED: "missed",
    }
)


def count_labels(scrubbed_file: Path) -> tuple[Counter[tuple[str, str]], int]:
    """Counts of (true type, tool label) over spans of values PII-RADAR detected, and the number of stories that
    the tool's masked text could not be aligned to."""
    radar_by_user = {r["user_id"]: r["scrubbed_text"] for r in read_jsonl(RADAR_FILE)}
    gt_by_user = load_gt_by_user_id(scrubbed_file)
    counts: Counter[tuple[str, str]] = Counter()
    unaligned = 0
    for record in read_jsonl(scrubbed_file):
        user_id, text = record["user_id"], record["text"]
        masks = mask_spans_in_filled(record["scrubbed_text"], text)
        if masks is None:
            unaligned += 1
            continue
        radar_text = radar_by_user[user_id]
        detected = [(t, v) for t, v in gt_by_user[user_id]["values"] if not value_spans(radar_text, t, v)]
        for pii_type, start, end in set(gt_occurrences(text, detected)):
            counts[pii_type, overlapping_pii_type(masks, start, end) or MISSED] += 1
    return counts, unaligned


def confusion_table(counts: Counter[tuple[str, str]], right_label: Mapping[str, str]) -> pd.DataFrame:
    """Counts with true types as rows and labels as columns, plus totals and both accuracies."""
    table = pd.Series(counts).unstack(fill_value=0).reindex(index=list(STORY_TYPES), fill_value=0)
    rights = list(dict.fromkeys(right_label.values()))
    label_order = [*rights, *sorted(set(table.columns) - {*rights, MISSED}), MISSED]
    table = table.reindex(columns=label_order, fill_value=0)
    right = pd.Series([table.at[t, right_label[t]] if t in right_label else 0 for t in STORY_TYPES], index=table.index)
    spans = table.sum(axis=1)
    table["spans"] = spans
    table["wrong label"] = spans - right - table[MISSED]
    table["accuracy, all detected spans (%)"] = 100 * right / spans
    table["accuracy, spans the tool also found (%)"] = 100 * right / (spans - table[MISSED])
    return table


def percent_matrix(table: pd.DataFrame) -> pd.DataFrame:
    """Tool label (rows) by true type (columns); each cell is the share of that type's spans, in percent."""
    labels = [c for c in table.columns if c in READABLE_LABEL]
    shares = 100 * table[labels].div(table["spans"], axis=0)
    return shares.T.rename(index=READABLE_LABEL, columns=READABLE_TYPE)


def plot_matrix(matrix: pd.DataFrame, path: Path, *, tool: str) -> None:
    setup_matplotlib()
    fig, ax = plt.subplots(figsize=heatmap_figsize(len(matrix)))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".1f",
        cmap=COUNT_CMAP,
        vmin=0,
        vmax=100,
        ax=ax,
        cbar_kws={"label": "share of spans (%)"},
    )
    ax.set_xlabel("true type of the value")
    ax.set_ylabel(f"label {tool} gave")
    ax.set_title(f"{tool} labels of story values that PII-RADAR detected (each column adds up to 100%)")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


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
    tool = FANCY_NAMES[scrubber]
    counts, unaligned = count_labels(STORIES_DIR / f"{STEM}.{scrubber}.jsonl")
    table = confusion_table(counts, RIGHT_LABEL_BY_SCRUBBER[scrubber])
    output_dir = output_root / scrubber
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path, md_path = output_dir / "confusion.csv", output_dir / "confusion.md"
    table.to_csv(csv_path)
    readable = table.rename(index=READABLE_TYPE, columns=READABLE_LABEL).round(1)
    readable.index.name = "true type"
    md_path.write_text(
        f"Which label {tool} gives each story value that PII-RADAR detected. One row per true type; counts are spans "
        "(every place a value appears). Accuracy is the share of spans with the right label.\n\n"
        + readable.to_markdown()
        + f"\n\nStories {tool}'s masked text could not be lined up with: {unaligned}.\n",
        encoding="utf-8",
    )
    matrix = percent_matrix(table)
    matrix_md, plot_path = output_dir / "confusion_percent.md", output_dir / "confusion_percent.png"
    matrix_md.write_text(
        f"Share of each true type's spans (columns) that got each {tool} label (rows), in percent. "
        "Each column adds up to 100%.\n\n" + matrix.round(1).to_markdown() + "\n",
        encoding="utf-8",
    )
    plot_matrix(matrix, plot_path, tool=tool)
    print(readable.to_string())
    print(matrix.round(1).to_string())
    print(f"column sums: {matrix.sum().round(6).to_dict()}")
    print(f"unaligned stories: {unaligned}")
    for path in (csv_path, md_path, matrix_md, plot_path):
        print(path.resolve())


if __name__ == "__main__":
    app()
