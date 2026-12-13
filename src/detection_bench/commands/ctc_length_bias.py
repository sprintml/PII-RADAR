"""Does a CTC decoder use the frames it gets? Length of its output against the target, at gold spans.

PII-RADAR writes each replacement through CTC (connectionist temporal classification): every source token of a span
becomes K frames (10 for PII-RADAR, 3 or 5 in the frame ablation), and the decoder merges repeated frames and drops
blank ones. The frame sweep (`src/detection_bench/commands/ctc_frames_ablation.py`) shows that 10 frames per token leave room for every
observed target. This check asks whether the decoder fills that room, or tends to stop short.

It decodes held-out training documents, whose targets are known, at their gold span boundaries: the model's own copy
gate is skipped, so a detector that clips a span cannot shorten the output. For each span it compares the number of
tokens the decoder wrote with the number of tokens in the target.

    # Once: a sample of the held-out split, with the same options as PII-RADAR's cache (all languages, 10 frames
    # per token); about 1% of 500000 sampled templates fall in the held-out split.
    uv run python -m src.radar.data.commands.precompute_template_profiles --language all \\
        --sample-documents 500000 --output data/detection_bench/ctc_length_bias/heldout_sample500000
    # Per model (one GPU), then the tables:
    for tag in radar_abl_frames3 radar_abl_frames5 radar_ckpts_7810 pii_radar; do
        uv run python -m src.detection_bench.commands.ctc_length_bias decode \\
            --cache data/detection_bench/ctc_length_bias/heldout_sample500000/validation.arrow --tag "$tag"
    done
    uv run python -m src.detection_bench.commands.ctc_length_bias summarize \\
        --tag radar_abl_frames3 --tag radar_abl_frames5 --tag radar_ckpts_7810 --tag pii_radar

Models, by scrub tag: `pii_radar` (PII-RADAR, final), and the frame ablation at its training step 7810:
`radar_abl_frames3`, `radar_abl_frames5` and `radar_ckpts_7810` (PII-RADAR's recipe at the same step, 10 frames).
All decode the same held-out documents, built at 10 frames per token. Some of their targets need more frames than a
3- or 5-frame span has, so those can only come out short; the "fits" rows keep only targets that fit.

Words used here:

- Held-out documents: the validation split of PII-RADAR's training mixture. The split is fixed by each template's
  ID, so the model never trained on these templates. The cache is rebuilt by the
  `src.radar.data.commands.precompute_template_profiles` command above.
- Gold span: a span the template marks as PII, with its source tokens and its target tokens (the profile's value).
- Checkable type: one of the 7 types in the cache with format rules
  (`src/detection_bench/benchmarks/structural_checks.py`): email,
  phone, credit card, birth date, national ID, tax ID and IP address.
- Valid target: a target of a checkable type that passes those format rules.
- Shorter, equal, longer: the output's number of tokens against the target's. An output with exactly the target's
  text counts as equal, also when the tokenizer splits the two differently.
- Fits: the target needs at most K frames per source token (one per token, plus one blank between equal neighbours).

Writes to outputs/detection_bench/radar_ablations/ctc_frames/:

- `ctc_length_bias_spans.<tag>.jsonl`: one line per gold span (decode).
- `ctc_length_bias_summary.csv` / `.tex`: per model, shares of spans where the output is shorter than, equal to and
  longer than the target, in tokens, for each group of spans, each also among targets longer than the source.
- `ctc_length_bias_by_type.csv`: the same per model and PII type, all spans.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Final

import pandas as pd
import pyarrow as pa
import torch
import typer

from src.detection_bench.commands.ctc_frames_ablation import LABEL_BY_SYSTEM
from src.detection_bench.benchmarks import ctc_capacity
from src.detection_bench.benchmarks import structural_checks as sc
from src.detection_bench.common.paths import OUTPUTS_DIR

OUT_DIR: Final = OUTPUTS_DIR / "radar_ablations" / "ctc_frames"
SPANS_FILE: Final = "ctc_length_bias_spans.{tag}.jsonl"
SUMMARY_STEM: Final = "ctc_length_bias_summary"
BY_TYPE_FILE: Final = "ctc_length_bias_by_type.csv"
# PII-RADAR's final export; the ablation tags resolve through `ctc_capacity.export_dir`.
FINAL_TAG: Final = "pii_radar"
FINAL_EXPORT: Final = ctc_capacity.EXPORTS_DIR / "PII-RADAR-pii_radar"
CHECKPOINT_FORMAT: Final = "checkpoint-{step}"
TAGS: Final = ("radar_abl_frames3", "radar_abl_frames5", "radar_ckpts_7810", FINAL_TAG)
LABEL_BY_TAG: Final = MappingProxyType(LABEL_BY_SYSTEM | {FINAL_TAG: "10 frames per token (PII-RADAR, final)"})
MODEL_HEADER: Final = "Model"
GROUP_HEADER: Final = "Spans used"
# Padded tokens per batch: bounds the attention memory of one forward pass.
DEFAULT_BATCH_TOKENS: Final = 32_768
# The profile field each checkable type is written from in the cache. IP addresses of both versions share one field;
# the IP rule accepts either version in either slot, so IPV4 stands for both.
KIND_BY_FIELD: Final = MappingProxyType(
    {
        "email": "EMAIL",
        "phone_number": "PHONE",
        "credit_card_number": "CREDIT_CARD",
        "date_of_birth": "DOB",
        "national_id": "NATIONAL_ID",
        "tax_id": "TAX_ID",
        "ip_address": "IPV4",
    }
)
SHORTER, EQUAL, LONGER = "shorter", "equal", "longer"
OUTCOMES: Final = (SHORTER, EQUAL, LONGER)
OUTCOME_HEADER: Final = MappingProxyType(
    {SHORTER: "Shorter than target (%)", EQUAL: "Same length as target (%)", LONGER: "Longer than target (%)"}
)
SPANS_HEADER: Final = "Spans"
ALL_SPANS: Final = "All gold spans"
FITTING_SPANS: Final = "Gold spans whose target fits the frames"
VALID_SPANS: Final = "Gold spans of checkable types with a valid target"
TARGET_LONGER: Final = " (target longer than source)"

app = typer.Typer(add_completion=False)


@dataclass(frozen=True)
class DecodedSpan:
    """One gold span: its lengths in tokens, its target and the decoder's output."""

    document_id: str
    pii_type: str
    source_tokens: int
    target_tokens: int
    target_frames: int
    frames_per_token: int
    output_tokens: int
    target_text: str
    output_text: str


def length_outcome(*, output_tokens: int, target_tokens: int) -> str:
    """Whether the output has fewer, as many or more tokens than the target."""
    if output_tokens < target_tokens:
        return SHORTER
    return EQUAL if output_tokens == target_tokens else LONGER


def span_outcome(span: Mapping[str, object]) -> str:
    """The length outcome of one saved span; an output with exactly the target's text has the target's length."""
    # One text can split into tokens in more than one way, so equal text can come with unequal token counts.
    if span["output_text"] == span["target_text"]:
        return EQUAL
    return length_outcome(output_tokens=int(span["output_tokens"]), target_tokens=int(span["target_tokens"]))


def read_rows(cache: Path, limit: int | None) -> list[dict]:
    """The held-out rows of a template cache (an Arrow stream), the first `limit` of them if given."""
    if not cache.is_file():
        raise FileNotFoundError(f"{cache} not found: build the held-out cache first (src.radar.data.commands.precompute_template_profiles, see the module docstring)")
    with pa.ipc.open_stream(cache) as reader:
        table = reader.read_all()
    if limit is not None:
        table = table.slice(0, limit)
    return table.select(["document_id", "input_ids", "profile_length", "edit_spans"]).to_pylist()


def batches(rows: Sequence[dict], batch_tokens: int) -> Iterator[list[dict]]:
    """Rows sorted by length, grouped so that a padded batch holds at most `batch_tokens` tokens."""
    batch: list[dict] = []
    for row in sorted(rows, key=lambda row: len(row["input_ids"])):
        if batch and len(row["input_ids"]) * (len(batch) + 1) > batch_tokens:
            yield batch
            batch = []
        batch.append(row)
    if batch:
        yield batch


def model_source(tag: str) -> tuple[Path, str | None]:
    """The export a scrub tag names, and the checkpoint to load from it (None: the export's only one)."""
    if tag == FINAL_TAG:
        return FINAL_EXPORT, None
    export = ctc_capacity.export_dir(tag)
    if tag.startswith(ctc_capacity.CHECKPOINT_PREFIX):
        return export, CHECKPOINT_FORMAT.format(step=tag.removeprefix(ctc_capacity.CHECKPOINT_PREFIX))
    return export, None


def load_model(tag: str, device: str) -> torch.nn.Module:
    """The model a scrub tag names, on `device`."""
    from transformers import AutoModel

    export, checkpoint = model_source(tag)
    options = {} if checkpoint is None else {"checkpoint": checkpoint}
    model = AutoModel.from_pretrained(str(export), trust_remote_code=True, **options)
    return model.to(torch.device(device)).eval()


@torch.no_grad()
def decode_batch(model: torch.nn.Module, rows: Sequence[dict]) -> list[DecodedSpan]:
    """Decode every gold span of `rows` from its own frames, as the export's `_decode` does for a gated span."""
    collapse_ctc = sys.modules[type(model).__module__].collapse_ctc
    blank_id = int(model.config.slot_token_id)
    tokenizer = model.tokenizer
    frames = int(model.config.upsample_factor)
    width = max(len(row["input_ids"]) for row in rows)
    pad_id = int(model.config.pad_token_id)
    # Left padding, as in training; the backbone counts positions from the first real token.
    input_ids = torch.tensor(
        [[pad_id] * (width - len(row["input_ids"])) + row["input_ids"] for row in rows], device=model.device
    )
    attention_mask = torch.tensor(
        [[0] * (width - len(row["input_ids"])) + [1] * len(row["input_ids"]) for row in rows], device=model.device
    )
    hidden = model._backbone(input_ids, attention_mask)
    document = model.document_mask(input_ids, attention_mask)
    spans: list[DecodedSpan] = []
    for index, row in enumerate(rows):
        positions = document[index].nonzero(as_tuple=True)[0]
        document_tokens = len(row["input_ids"]) - row["profile_length"]
        if len(positions) != document_tokens:
            raise ValueError(
                f"{row['document_id']}: model sees {len(positions)} document tokens, row has {document_tokens}"
            )
        for edit in row["edit_spans"]:
            start, end = int(edit["source_start"]), int(edit["source_end"])
            states = hidden[index, positions[start] : positions[end - 1] + 1]
            output = collapse_ctc(model._lm_logits(model.expand_frames(states)).argmax(dim=-1).tolist(), blank_id)
            spans.append(
                DecodedSpan(
                    document_id=row["document_id"],
                    pii_type=edit["pii_type"],
                    source_tokens=end - start,
                    target_tokens=len(edit["target_ids"]),
                    target_frames=ctc_capacity.ctc_frames_needed(edit["target_ids"]),
                    frames_per_token=frames,
                    output_tokens=len(output),
                    target_text=tokenizer.decode(edit["target_ids"]).strip(),
                    output_text=tokenizer.decode(output).strip(),
                )
            )
    return spans


@app.command()
def decode(
    cache: Annotated[Path, typer.Option(help="The held-out split of a template cache: <cache>/validation.arrow.")],
    tag: Annotated[str, typer.Option(help=f"Scrub tag of the model, one of {TAGS}.")] = FINAL_TAG,
    out_dir: Path = OUT_DIR,
    device: str = "cuda",
    batch_tokens: int = DEFAULT_BATCH_TOKENS,
    limit: Annotated[int | None, typer.Option(help="Decode only the first this many documents (smoke test).")] = None,
) -> None:
    """Decode every gold span of the held-out documents and save one line per span."""
    rows = read_rows(cache, limit)
    model = load_model(tag, device)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / SPANS_FILE.format(tag=tag)
    with path.open("w") as handle:
        for number, batch in enumerate(batches(rows, batch_tokens)):
            for span in decode_batch(model, batch):
                handle.write(json.dumps(asdict(span)) + "\n")
            if number % 50 == 0:
                typer.echo(f"batch {number}: {len(batch)} documents of up to {len(batch[-1]['input_ids'])} tokens")
    typer.echo(f"{len(rows)} documents decoded -> {path.resolve()}")


def valid_target(span: Mapping[str, object]) -> bool:
    """Whether the span is of a checkable type and its target passes that type's format rules."""
    kind = KIND_BY_FIELD.get(str(span["pii_type"]))
    return kind is not None and sc.check(str(span["target_text"]), kind) in sc.ACCEPTED


def outcome_row(spans: pd.DataFrame) -> dict[str, object]:
    """Number of spans and the percentage with each length outcome."""
    shares = spans["outcome"].value_counts(normalize=True)
    return {SPANS_HEADER: len(spans)} | {OUTCOME_HEADER[name]: 100 * shares.get(name, 0.0) for name in OUTCOMES}


def summary_table(spans: pd.DataFrame) -> pd.DataFrame:
    """One model's length outcomes for all spans, targets that fit the frames and valid checkable targets, each also
    among targets longer than the source."""
    longer = spans["target_tokens"] > spans["source_tokens"]
    fits = spans["target_frames"] <= spans["frames_per_token"] * spans["source_tokens"]
    masks = {ALL_SPANS: pd.Series(True, index=spans.index), FITTING_SPANS: fits, VALID_SPANS: spans["valid_target"]}
    groups = {
        name + suffix: mask & extra
        for name, mask in masks.items()
        for suffix, extra in (("", True), (TARGET_LONGER, longer))
    }
    return pd.DataFrame([outcome_row(spans[mask]) for mask in groups.values()], index=list(groups))


def read_spans(path: Path) -> pd.DataFrame:
    """The saved spans of one model, with their length outcome and whether their target is valid."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: run `decode` for this model first")
    spans = pd.read_json(path, lines=True)
    return spans.assign(
        outcome=[span_outcome(span) for span in spans.to_dict("records")],
        valid_target=[valid_target(span) for span in spans.to_dict("records")],
    )


@app.command()
def summarize(out_dir: Path = OUT_DIR, tags: Annotated[list[str] | None, typer.Option("--tag")] = None) -> None:
    """Tabulate the saved spans of each model: shorter, equal and longer outputs, per group of spans."""
    spans_by_tag = {tag: read_spans(out_dir / SPANS_FILE.format(tag=tag)) for tag in tags or TAGS}
    summary = pd.concat(
        {LABEL_BY_TAG[tag]: summary_table(spans) for tag, spans in spans_by_tag.items()},
        names=[MODEL_HEADER, GROUP_HEADER],
    )
    by_type = pd.DataFrame(
        [
            {MODEL_HEADER: LABEL_BY_TAG[tag], "PII type": name} | outcome_row(group)
            for tag, spans in spans_by_tag.items()
            for name, group in spans.groupby("pii_type")
        ]
    ).set_index([MODEL_HEADER, "PII type"])
    summary.to_csv(out_dir / f"{SUMMARY_STEM}.csv", float_format="%.2f")
    (out_dir / f"{SUMMARY_STEM}.tex").write_text(summary.to_latex(float_format="%.2f"))
    by_type.to_csv(out_dir / BY_TYPE_FILE, float_format="%.2f")
    with pd.option_context("display.width", 250, "display.max_columns", 10, "display.float_format", "{:.2f}".format):
        typer.echo(summary.to_string())
    for tag, spans in spans_by_tag.items():
        exact = (spans["output_text"] == spans["target_text"]).mean()
        typer.echo(
            f"{LABEL_BY_TAG[tag]}: {spans['document_id'].nunique()} documents, {len(spans)} spans, "
            f"{100 * exact:.2f}% exact text"
        )
    typer.echo(
        "\n".join(
            str((out_dir / name).resolve()) for name in (f"{SUMMARY_STEM}.csv", f"{SUMMARY_STEM}.tex", BY_TYPE_FILE)
        )
    )


if __name__ == "__main__":
    app()
