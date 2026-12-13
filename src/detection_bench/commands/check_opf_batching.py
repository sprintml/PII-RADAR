"""Check OPF's batched path against its one-document path: same spans, how fast, and which batch sizes fit.

    .venv-vllm/bin/python -m src.detection_bench.commands.check_opf_batching \\
        --input data/detection_bench/benchmarks/nemotron_test/documents.jsonl \\
        --documents 512 --batch-sizes 1,8,32,64,128,256 --out outputs/detection_bench/opf_batching/nemotron_test.json

The reference is opf's own `OPF.redact`, one document at a time. Every batch size runs the wrapper's batched path
on the same documents, records documents per second and peak GPU memory, and counts documents whose spans differ
from the reference. A batch size that runs out of GPU memory is recorded as such and larger ones are skipped.
Set `OPF_MOE_TRITON=1` in the environment for opf's fast mixture-of-experts kernels.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

import torch
import typer

from src.detection_bench.pii_detect.privacy_filter_detector import PrivacyFilterDetector

app = typer.Typer(add_completion=False)

TEXT_COLUMN = "text"


def _spans(detections: Sequence[object]) -> list[tuple[int, int, str]]:
    return [(d.start, d.end, d.pii_type) for d in detections]  # type: ignore[attr-defined]


def _reference_spans(detector: PrivacyFilterDetector, texts: Sequence[str]) -> list[list[tuple[int, int, str]]]:
    """Spans from opf's own one-document `redact`, mapped the same way the wrapper maps them."""
    return [_spans(detector._spans_to_detections(r.text, r.detected_spans)) for r in map(detector._opf.redact, texts)]


def _timed_run(
    detector: PrivacyFilterDetector, texts: Sequence[str], batch_size: int
) -> tuple[list[list[tuple[int, int, str]]], float, float]:
    """The batched path over `texts`: spans per document, seconds, and peak GPU memory in GB."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    spans = [
        _spans(detections)
        for first in range(0, len(texts), batch_size)
        for _source, detections in detector._redact_batch(texts[first : first + batch_size])
    ]
    torch.cuda.synchronize()
    return spans, time.perf_counter() - start, torch.cuda.max_memory_allocated() / 1e9


@app.command()
def main(
    input_path: Annotated[Path, typer.Option("--input", exists=True, help="Benchmark documents (JSON lines).")],
    documents: Annotated[int, typer.Option(help="How many documents from the start of the file to use.")],
    batch_sizes: Annotated[str, typer.Option(help="Comma-separated batch sizes to try, smallest first.")],
    out: Annotated[Path, typer.Option(help="Where to write the JSON summary.")],
) -> None:
    """Compare the batched path with opf's reference on one benchmark and write a JSON summary."""
    with input_path.open(encoding="utf-8") as handle:
        texts = [json.loads(line)[TEXT_COLUMN] for _, line in zip(range(documents), handle)]
    texts = [text for text in texts if text.strip()]
    detector = PrivacyFilterDetector(device="cuda:0")
    _reference_spans(detector, texts[:2])  # Warm-up: load weights and compile kernels outside the timer.
    torch.cuda.synchronize()
    start = time.perf_counter()
    reference = _reference_spans(detector, texts)
    torch.cuda.synchronize()
    reference_seconds = time.perf_counter() - start
    rows: list[dict[str, object]] = [
        {"batch_size": "reference (one at a time)", "docs_per_s": len(texts) / reference_seconds, "differing_docs": 0}
    ]
    for batch_size in (int(size) for size in batch_sizes.split(",")):
        try:
            spans, seconds, peak_gb = _timed_run(detector, texts, batch_size)
        except torch.cuda.OutOfMemoryError:
            rows.append({"batch_size": batch_size, "out_of_memory": True})
            torch.cuda.empty_cache()
            break
        rows.append(
            {
                "batch_size": batch_size,
                "docs_per_s": len(texts) / seconds,
                "peak_gpu_gb": peak_gb,
                "differing_docs": sum(got != want for got, want in zip(spans, reference)),
                "differing_spans": sum(len(set(got) ^ set(want)) for got, want in zip(spans, reference)),
                "reference_spans": sum(len(want) for want in reference),
            }
        )
    summary = {
        "input": str(input_path),
        "documents": len(texts),
        "mean_characters": sum(map(len, texts)) / len(texts),
        "max_characters": max(map(len, texts)),
        "opf_moe_triton": os.environ.get("OPF_MOE_TRITON", "0"),
        "gpu": torch.cuda.get_device_name(0),
        "runs": rows,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    typer.echo(json.dumps(summary, indent=2))


if __name__ == "__main__":
    app()
