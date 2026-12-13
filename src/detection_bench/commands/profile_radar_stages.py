"""Time each stage of PII-RADAR on one benchmark, to find where its time goes and test speed-ups.

    .venv/bin/python -m src.detection_bench.commands.profile_radar_stages \\
        --input data/detection_bench/benchmarks/nemotron_test/documents.jsonl \\
        --model-dir <export> --documents 512 --batch-size 32 --out outputs/detection_bench/radar_profile/nemotron_test.json

Two speed-ups can be switched on: `--sort-by-length` batches documents of similar length together, and `--packed`
runs each batch as one row of real tokens with no padding, where FlexAttention (PyTorch >= 2.5, compiled through
Triton) keeps every document attending only to itself. The rewritten texts are saved next to the summary, so runs
can be checked against each other.

Each stage is a method of the scrubber or the model; it is wrapped with a timer that waits for the GPU before
and after. Stages nest (the model's forward holds the backbone and the decode), so the summary also reports
"other": the total minus the top-level stages. It also counts padded tokens, the share of compute spent on padding.
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any

import torch
import typer

from src.detection_bench.pii_detect.radar import COPY_PROBABILITIES_COLUMN, RadarScrubber

app = typer.Typer(add_completion=False)

TEXT_COLUMN = "text"
WARMUP_BATCHES = 2
# (object attribute path, stage name, top level?). Top-level stages do not overlap each other.
MODEL_STAGES = (
    ("sample_profile_ids", "profile sampling", True),
    ("_tokenize_documents", "document tokenization", True),
    ("forward", "model forward (backbone + gate + decode)", True),
    ("_backbone", "  backbone (Qwen3 0.6B)", False),
    ("_decode", "  span decode (CTC, Python loops)", False),
)
SCRUBBER_STAGES = (
    ("_pieces", "split into pieces (tokenizes once)", True),
    ("_gate_rows", "gate rows (tokenizes again)", True),
    ("_regenerate", "ledger building", True),
)


def _wrap(owner: Any, attribute: str, name: str, seconds: dict[str, float]) -> None:
    original: Callable[..., Any] = getattr(owner, attribute)

    def timed(*args: Any, **kwargs: Any) -> Any:
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = original(*args, **kwargs)
        torch.cuda.synchronize()
        seconds[name] += time.perf_counter() - start
        return result

    setattr(owner, attribute, timed)


@app.command()
def main(
    input_path: Annotated[Path, typer.Option("--input", exists=True, help="Benchmark documents (JSON lines).")],
    model_dir: Annotated[str, typer.Option(help="PII-RADAR export to time.")],
    documents: Annotated[int, typer.Option(help="How many documents from the start of the file to use.")],
    batch_size: Annotated[int, typer.Option(help="Documents per scrub batch, as in the timing runs.")],
    out: Annotated[Path, typer.Option(help="Where to write the JSON summary.")],
    sort_by_length: Annotated[bool, typer.Option(help="Batch documents of similar length together.")] = False,
    packed: Annotated[bool, typer.Option(help="One padding-free row per batch, with FlexAttention.")] = False,
) -> None:
    """Run the scrubber over the documents and write seconds per stage."""
    with input_path.open(encoding="utf-8") as handle:
        texts = [json.loads(line)[TEXT_COLUMN] for _, line in zip(range(documents), handle)]
    if sort_by_length:
        texts = sorted(texts, key=len)
    scrubber = RadarScrubber(model_dir, device="cuda:0", packed=packed)
    model = scrubber._model
    batches = [texts[i : i + batch_size] for i in range(0, len(texts), batch_size)]
    for batch in batches[:WARMUP_BATCHES]:
        scrubber.scrub_batch_detailed(batch)

    seconds: dict[str, float] = defaultdict(float)
    tokens = {"real": 0, "padded": 0}
    for attribute, name, _ in MODEL_STAGES:
        _wrap(model, attribute, name, seconds)
    for attribute, name, _ in SCRUBBER_STAGES:
        _wrap(scrubber, attribute, name, seconds)
    original_backbone = model._backbone

    def counting_backbone(input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        tokens["real"] += int(attention_mask.sum())
        tokens["padded"] += attention_mask.numel()
        return original_backbone(input_ids, attention_mask)

    model._backbone = counting_backbone

    torch.cuda.synchronize()
    start = time.perf_counter()
    results = [scrubber.scrub_batch_detailed(batch) for batch in batches]
    torch.cuda.synchronize()
    total = time.perf_counter() - start

    top = sum(seconds[name] for _, name, is_top in MODEL_STAGES + SCRUBBER_STAGES if is_top)
    stages = {name: seconds[name] for _, name, _ in MODEL_STAGES + SCRUBBER_STAGES}
    stages["other (reassembly, gate column, ...)"] = total - top
    summary = {
        "input": str(input_path),
        "model_dir": model_dir,
        "documents": len(texts),
        "batch_size": batch_size,
        "sort_by_length": sort_by_length,
        "packed": packed,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "seconds_total": total,
        "seconds_per_document": total / len(texts),
        "padding_share": 1 - tokens["real"] / tokens["padded"],
        "stage_seconds": stages,
        "stage_share": {name: value / total for name, value in stages.items()},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    # Per source text: the rewrite and the gate's stored [start, end, P(copy)] triples, to check runs against each other.
    output_by_source = {
        source: {"text": text, "gate": json.loads(gate)}
        for batch, (rewritten, columns) in zip(batches, results)
        for source, text, gate in zip(batch, rewritten, columns[COPY_PROBABILITIES_COLUMN])
    }
    out.with_suffix(".outputs.json").write_text(json.dumps(output_by_source), encoding="utf-8")
    json.dump(summary, sys.stdout, indent=2)


if __name__ == "__main__":
    app()
