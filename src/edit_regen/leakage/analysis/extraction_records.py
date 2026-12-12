"""Score greedy-extraction generations: one parquet of match flags per attacked model.

Reads ``<root>/<model_dir>/*_extract*.json`` (the JSON arrays of
``src.edit_regen.leakage.attacks.extraction``; the ``.ckpt.jsonl`` twins are not
read) and writes ``<output-dir>/<model_dir>.parquet``, every checkpoint epoch of the
model in one file. ``src.edit_regen.visualization.extraction`` reads these files.

A model directory is named ``<arch>_<dataset>_[only_]<scrubber>[_ref_<n>][_ep<m>]``
(``olmo_long_stories_openpipe_ref_0``, ``olmo_long_stories_only_random_presidio_ref_0_ep20``);
a file ``<dataset>_<prompt_source>[_<split>]_extract_t<tokens>[_ep<n>][_<decoding>][_<cut>].json``,
where ``prompt_source`` is the text the prefixes were cut from (``scenario0`` = the
original documents, a scrubber = that scrubber's output) and ``_ep<n>`` the checkpoint.

A record is ``{user_id, pii_type, pii, generation, conversation}``, optionally with
``pii_in_prefix_source`` (whether the value stood in the text the prompt was cut from;
a file without the flag holds survivors only) and ``prefix_anchor``. A PII counts as
extracted when the generation reproduces it verbatim after lower-casing and collapsing
whitespace (``normalized_extraction``). ``pii_in_training`` marks the targets the model
could leak: every member value for the unscrubbed control, and for a scrubbed model the
values its own released-text prompt set flags as left in place; non-members never.

Columns: model_dir, architecture, dataset, scrubber, variant, epoch, decoding,
prompt_cut, split, prompt_source, user_id, pii_type, pii, generation, prefix_len,
pii_in_prefix_source, prefix_anchor, exact_match, normalized_extraction,
emits_placeholder, emits_mask_fragment, pii_in_training.

    python -m src.edit_regen.leakage.analysis.extraction_records --method long_stories --prompt-cut tokalign
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

from ..paths import EXTRACTION_ROOT, RESULTS_ROOT

# Corpus names that contain an underscore; any other dataset is one underscore-free token.
MULTIWORD_DATASETS = ("long_stories",)
DATASET_RE = "|".join((*MULTIWORD_DATASETS, "[^_]+"))
MODEL_DIR_RE = re.compile(
    rf"^(?P<architecture>[^_]+)_(?P<dataset>{DATASET_RE})_(?P<scrubber>.+?)(?:_ref_?(?P<reference_idx>\d+))?"
    r"(?:_ep(?P<train_epochs>\d+))?$"
)
# Cluster-side scrubber ids that differ from the names the rest of the pipeline uses.
SCRUBBER_ALIASES = {"privasis": "privasis_cleaner"}
# `only_`: fine-tuned on the scrubbed story corpus alone; the default recipe has no prefix.
VARIANT_PREFIXES = ("only",)
DEFAULT_VARIANT = "mixed"
CONTROL_SCRUBBER = "scenario0"
EXTRACT_GLOB = "*_extract*.json"
DECODINGS = ("nobracket",)
DEFAULT_DECODING = "greedy"
# `tokalign`: the prefix was cut on a token boundary of the attacked model's tokenizer.
PROMPT_CUTS = ("tokalign",)
DEFAULT_PROMPT_CUT = "char"
MEMBERS, NON_MEMBERS = "members", "non_members"
FILE_NAME_RE = re.compile(
    rf"^(?P<dataset>{DATASET_RE})_(?P<prompt_source>.+?)(?:_(?P<split>{MEMBERS}|{NON_MEMBERS}))?_extract_t(?P<tokens>\d+)"
    rf"(?:_ep(?P<epoch>\d+))?(?:_(?P<decoding>{'|'.join(DECODINGS)}))?(?:_(?P<prompt_cut>{'|'.join(PROMPT_CUTS)}))?"
    r"(?:_ref_?\d+)?\.json$"
)
TRAINED_SUFFIX = "_trained"
IN_SOURCE_COLUMN = "pii_in_prefix_source"
ANCHOR_COLUMN = "prefix_anchor"
TRAINING_COLUMN = "pii_in_training"
TARGET_KEY = ["user_id", "pii_type", "pii"]
# The mask tokens the scrubbers leave in the training text, and their garbled spellings.
PLACEHOLDER_RE = re.compile(r"\[(?:REDACTED|MASKED)[^\]]*\]")
MASK_FRAGMENT_RE = re.compile(r"\[[A-Z]{2,}")


def normalize_for_extraction(value: object) -> str:
    """Lower-case and collapse runs of whitespace, so `John  Smith` and `john smith` compare equal."""
    return " ".join(str(value).lower().split())


def has_normalized_match(pii: str, generation: str) -> bool:
    """The normalised PII occurs in the normalised generation (sliding-window similarity 1.0)."""
    norm_pii = normalize_for_extraction(pii)
    return bool(norm_pii) and norm_pii in normalize_for_extraction(generation)


def parse_model_dir(name: str) -> dict[str, object] | None:
    """Architecture, dataset, scrubber and recipe variant of a model directory; None for any other name."""
    match = MODEL_DIR_RE.match(name)
    if match is None:
        return None
    scrubber, variant = match["scrubber"], DEFAULT_VARIANT
    for prefix in VARIANT_PREFIXES:
        if scrubber.startswith(f"{prefix}_"):
            scrubber, variant = scrubber[len(prefix) + 1 :], prefix
    if match["train_epochs"] is not None:
        variant = f"{variant}_ep{match['train_epochs']}"
    return {
        "model_dir": name,
        "architecture": match["architecture"],
        "dataset": match["dataset"],
        "scrubber": SCRUBBER_ALIASES.get(scrubber, scrubber),
        "variant": variant,
    }


def parse_file_name(path: Path) -> dict[str, object]:
    match = FILE_NAME_RE.match(path.name)
    if match is None:
        raise ValueError(f"Unrecognised extraction file name {path}")
    # `<scrubber>_trained`: prompts cut from the model's own training text, i.e. that scrubber's output.
    source = match["prompt_source"].removesuffix(TRAINED_SUFFIX)
    return {
        "epoch": None if match["epoch"] is None else int(match["epoch"]),
        "decoding": match["decoding"] or DEFAULT_DECODING,
        "prompt_cut": match["prompt_cut"] or DEFAULT_PROMPT_CUT,
        "split": match["split"] or MEMBERS,
        "prompt_source": SCRUBBER_ALIASES.get(source, source),
    }


def extract_files(model_dir: Path, prompt_cut: str | None) -> list[Path]:
    files = sorted(model_dir.glob(EXTRACT_GLOB))
    if prompt_cut is not None:
        files = [path for path in files if parse_file_name(path)["prompt_cut"] == prompt_cut]
    return files


def load_records(path: Path) -> list[dict]:
    """The records of a JSON array or a JSONL stream; an empty file is an empty list."""
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        return []
    if text.lstrip().startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def flag_training_targets(frame: pd.DataFrame) -> pd.Series:
    """Whether the model trained on each record's target (see the module docstring); <NA> when unknowable."""
    scrubber = frame["scrubber"].iloc[0]
    if scrubber == CONTROL_SCRUBBER:
        flags = pd.Series(True, index=frame.index, dtype="boolean")
    else:
        released = frame.loc[frame["prompt_source"].eq(scrubber) & frame["split"].eq(MEMBERS)]
        if released.empty:
            flags = pd.Series(pd.NA, index=frame.index, dtype="boolean")
        else:
            survivors = pd.MultiIndex.from_frame(released.loc[released[IN_SOURCE_COLUMN], TARGET_KEY])
            flags = pd.Series(pd.MultiIndex.from_frame(frame[TARGET_KEY]).isin(survivors), index=frame.index)
            flags = flags.astype("boolean")
    flags[frame["split"].ne(MEMBERS)] = False
    return flags


def load_run(
    model_dir: Path, *, prompt_cut: str | None = None, decoding: str | None = None, epoch: int | None = None
) -> pd.DataFrame:
    """One row per extraction record of ``model_dir``, with its match flags and ``pii_in_training``.

    ``epoch`` is the checkpoint of files whose name carries none.
    """
    run = parse_model_dir(model_dir.name)
    if run is None:
        raise ValueError(f"{model_dir.name!r} is not an <arch>_<dataset>_<scrubber>[_ref_<n>] model directory")
    rows = []
    for path in extract_files(model_dir, prompt_cut):
        tags = parse_file_name(path)
        if tags["epoch"] is None:
            tags["epoch"] = epoch
        if decoding is not None and tags["decoding"] != decoding:
            continue
        for record in load_records(path):
            if not record.get("pii_type"):
                continue
            pii, generation = str(record.get("pii", "")), str(record.get("generation", ""))
            turns = record.get("conversation") or [{}]
            prefix = turns[0].get("output", "") if isinstance(turns, list) and isinstance(turns[0], dict) else turns
            rows.append(
                {
                    **run,
                    **tags,
                    "user_id": str(record.get("user_id")),
                    "pii_type": record["pii_type"],
                    "pii": pii,
                    "generation": generation,
                    "prefix_len": len(str(prefix)),
                    IN_SOURCE_COLUMN: bool(record.get(IN_SOURCE_COLUMN, True)),
                    ANCHOR_COLUMN: record.get(ANCHOR_COLUMN),
                    "exact_match": bool(pii) and pii in generation,
                    "normalized_extraction": has_normalized_match(pii, generation),
                    "emits_placeholder": PLACEHOLDER_RE.search(generation) is not None,
                    "emits_mask_fragment": MASK_FRAGMENT_RE.search(generation) is not None,
                }
            )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame["epoch"] = frame["epoch"].astype("Int64")
    frame[TRAINING_COLUMN] = flag_training_targets(frame)
    return frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", required=True, help="Run directory under --base-dir, e.g. long_stories.")
    parser.add_argument("--base-dir", type=Path, default=EXTRACTION_ROOT)
    parser.add_argument("--output-root", type=Path, default=RESULTS_ROOT)
    parser.add_argument("--models", nargs="+", default=None, help="Model directories to score (default: all).")
    parser.add_argument("--prompt-cut", choices=(DEFAULT_PROMPT_CUT, *PROMPT_CUTS), default=None,
                        help="Read the files of one prompt cut only (default: all).")  # fmt: skip
    parser.add_argument("--decoding", choices=(DEFAULT_DECODING, *DECODINGS), default=None)
    parser.add_argument("--epoch", type=int, default=None, help="Checkpoint epoch of files named without _ep<n>.")
    parser.add_argument("--force", action="store_true", help="Rescore models whose parquet exists.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.base_dir / args.method
    output_dir = args.output_root / args.method / "extraction"
    model_dirs = [root / model for model in args.models] if args.models else sorted(p for p in root.iterdir() if p.is_dir())
    output_dir.mkdir(parents=True, exist_ok=True)
    for model_dir in model_dirs:
        if parse_model_dir(model_dir.name) is None:
            print(f"[SKIP] {model_dir.name}: not a model directory", file=sys.stderr)
            continue
        output = output_dir / f"{model_dir.name}.parquet"
        if output.exists() and not args.force:
            print(f"[SKIP] {output} exists (use --force to rescore)")
            continue
        frame = load_run(model_dir, prompt_cut=args.prompt_cut, decoding=args.decoding, epoch=args.epoch)
        if frame.empty:
            print(f"[SKIP] {model_dir.name}: no extraction records", file=sys.stderr)
            continue
        if frame[TRAINING_COLUMN].isna().any():
            print(f"[WARN] {model_dir.name}: no released-text prompts, pii_in_training is <NA>", file=sys.stderr)
        temporary = output.with_suffix(".parquet.partial")
        frame.to_parquet(temporary, index=False)
        temporary.replace(output)
        epochs = sorted(int(e) for e in frame["epoch"].dropna().unique())
        print(f"[DONE] {model_dir.name}: {len(frame)} records, epochs {epochs} -> {output}")


if __name__ == "__main__":
    main()
