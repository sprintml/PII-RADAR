"""Diff each pii_detect wrapper against a minimal vanilla upstream invocation on a fixed, deterministic
sample of corpus documents.

    uv run python -m src.detection_bench.commands.audit_scrubbers_smoke --detectors presidio,piiranha --device cuda:0

The openpipe vanilla run is a subprocess because importing ``pii_detect.openpipe_detector`` monkeypatches
``pii_redaction.redactor.parse_tagged_string`` process-wide.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import typer

from src.detection_bench.common.paths import DATA_DIR, OUTPUTS_DIR, REPO_ROOT

CORPORA_ROOT = DATA_DIR / "corpora"
DEFAULT_OUT_DIR = OUTPUTS_DIR / "scrubber_audit"
# The same checkpoint `privacy_filter_detector.DEFAULT_OPF_CHECKPOINT` falls back to (the repo's `models/`).
OPF_CHECKPOINT = str(REPO_ROOT / "models" / "opf_privacy_filter")
PIIRANHA_MODEL = "iiiorg/piiranha-v1-detect-personal-information"
PRIVASIS_CLEANER_MODEL = "nvidia/Privasis-Cleaner-0.6B"
PPLX_MODEL = "perplexity-ai/pplx-pii-masking"

SPAN_DETECTORS = ("presidio", "scrubadub", "piiranha", "pplx", "privacy_filter", "openpipe")
ALL_DETECTORS = SPAN_DETECTORS + ("privasis_cleaner",)

app = typer.Typer(add_completion=False)


@dataclass(frozen=True)
class Sample:
    sample_id: str
    text: str
    gold_labels: tuple[str, ...]


def _load_jsonl(path: Path) -> Iterable[dict]:
    with path.open() as handle:
        for line in handle:
            yield json.loads(line)


def build_samples() -> list[Sample]:
    """Deterministic sample: label cover over openpii_english + 4 long privasis docs."""
    samples: list[Sample] = []

    docs = list(_load_jsonl(CORPORA_ROOT / "openpii_english" / "documents.jsonl"))
    needed = {label for doc in docs for label in doc["labels"]}
    for doc in docs:
        new = needed & set(doc["labels"])
        if len(new) >= 2:
            samples.append(Sample(doc["sample_id"], doc["text"], tuple(sorted(doc["labels"]))))
            needed -= new
        if not needed:
            break

    long_docs = _load_jsonl(CORPORA_ROOT / "privasis_english" / "documents.jsonl")
    picked = 0
    for doc in long_docs:
        if 2000 <= len(doc["text"]) <= 4000 and len(set(doc["labels"])) >= 3:
            samples.append(Sample(doc["sample_id"], doc["text"], tuple(sorted(doc["labels"]))))
            picked += 1
        if picked == 4:
            break
    return samples


def _span_key(start: int, end: int, pii_type: str) -> str:
    return f"{start}:{end}:{pii_type}"


def _ours_spans(detector_name: str, texts: Sequence[str], device: str) -> list[list[dict]]:
    from src.detection_bench.pii_detect import get_detector

    kwargs = {} if detector_name in {"presidio", "scrubadub"} else {"device": device}
    detector = get_detector(detector_name, **kwargs)
    batches = detector.detect_batch(list(texts))
    return [
        [
            {"start": d.start, "end": d.end, "type": d.pii_type, "value": d.value, "score": d.score}
            for d in dets
        ]
        for dets in batches
    ]


def _vanilla_presidio(texts: Sequence[str]) -> list[list[dict]]:
    # Card/docs quickstart: bare AnalyzerEngine with defaults, no entities filter.
    from presidio_analyzer import AnalyzerEngine

    analyzer = AnalyzerEngine()
    return [
        [
            {"start": r.start, "end": r.end, "type": r.entity_type, "value": text[r.start:r.end], "score": r.score}
            for r in analyzer.analyze(text=text, language="en")
        ]
        for text in texts
    ]


def _vanilla_scrubadub(texts: Sequence[str]) -> list[list[dict]]:
    # Docs quickstart: default Scrubber, iter_filth.
    import scrubadub

    scrubber = scrubadub.Scrubber(locale="en_US")
    return [
        [
            {"start": f.beg, "end": f.end, "type": f.type.upper(), "value": f.text, "score": 1.0}
            for f in scrubber.iter_filth(text)
        ]
        for text in texts
    ]


def _vanilla_piiranha(texts: Sequence[str], device: str) -> list[list[dict]]:
    # Model card one-liner: bare pipeline, no aggregation_strategy, no length override.
    from transformers import pipeline

    from src.detection_bench.pii_detect.base import pipeline_device_index

    ner = pipeline("token-classification", model=PIIRANHA_MODEL, device=pipeline_device_index(device))
    results = []
    for text in texts:
        ents = ner(text)
        results.append(
            [
                {
                    "start": e["start"],
                    "end": e["end"],
                    "type": e.get("entity", e.get("entity_group", "?")),
                    "value": text[e["start"] : e["end"]],
                    "score": float(e["score"]),
                }
                for e in ents
            ]
        )
    return results


def _vanilla_pplx(texts: Sequence[str], device: str) -> list[list[dict]]:
    # Model card one-liner: `AutoModel.from_pretrained(..., trust_remote_code=True)` then `predict` per document,
    # i.e. one forward per text and a silent cut at `max_seq_len`; the wrapper batches and windows instead.
    from transformers import AutoModel

    model = AutoModel.from_pretrained(PPLX_MODEL, trust_remote_code=True, dtype="auto")
    model.to(device)
    model.eval()
    results = []
    for text in texts:
        spans, _ = model.predict(text)
        results.append(
            [
                {
                    "start": s.start,
                    "end": s.end,
                    "type": s.label,
                    "value": text[s.start : s.end],
                    "score": float(s.score),
                }
                for s in spans
            ]
        )
    return results


def _vanilla_privacy_filter(texts: Sequence[str], device: str) -> list[list[dict]]:
    # README usage: OPF with library defaults (checkpoint passed explicitly: offline node).
    # OPF_MOE_TRITON=0 is required to run at all with triton 3.1; it is the one knob shared with the wrapper.
    os.environ.setdefault("OPF_MOE_TRITON", "0")
    from opf._api import OPF

    opf = OPF(model=OPF_CHECKPOINT, device="cuda" if device.startswith("cuda") else "cpu")
    results = []
    for text in texts:
        redaction = opf.redact(text)
        results.append(
            [
                {"start": s.start, "end": s.end, "type": s.label, "value": s.text, "score": 1.0}
                for s in redaction.detected_spans
            ]
        )
    return results


_OPENPIPE_WORKER_SOURCE = """
import json, sys
from pii_redaction.redactor import PIIRedactor, PIIHandlingMode

texts = json.loads(sys.stdin.read())
redactor = PIIRedactor()
tagged = redactor.tag_pii_in_documents(texts, mode=PIIHandlingMode.TAG)
json.dump(tagged, sys.stdout)
"""


def _vanilla_openpipe(texts: Sequence[str]) -> list[list[dict]]:
    """Run upstream tag_pii_in_documents un-patched, with shipped sampling, in a subprocess."""
    import re

    proc = subprocess.run(
        [sys.executable, "-c", _OPENPIPE_WORKER_SOURCE],
        input=json.dumps(list(texts)),
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        check=False,
    )
    if proc.returncode != 0:
        return [[{"error": proc.stderr[-2000:]}] for _ in texts]
    tagged_docs = json.loads(proc.stdout)

    tag_re = re.compile(r"<PII:(\w+)>(.*?)</PII:\1>", re.DOTALL)
    results = []
    for text, tagged in zip(texts, tagged_docs):
        spans = []
        clean_offset = 0
        for match in tag_re.finditer(tagged):
            clean_before = len(tag_re.sub(r"\2", tagged[: match.start()]))
            value = match.group(2)
            start = text.find(value, clean_offset) if value else -1
            if start < 0:
                start = clean_before
            spans.append(
                {"start": start, "end": start + len(value), "type": match.group(1).upper(), "value": value, "score": 1.0}
            )
            clean_offset = start + len(value)
        results.append(spans)
    return results


def _wrapper_label_mapping(name: str) -> dict[str, str]:
    if name == "privacy_filter":
        from src.detection_bench.pii_detect.privacy_filter_detector import DEFAULT_PRIVACY_FILTER_LABEL_MAPPING

        return dict(DEFAULT_PRIVACY_FILTER_LABEL_MAPPING)
    if name == "openpipe":
        from src.detection_bench.pii_detect.openpipe_detector import DEFAULT_OPENPIPE_LABEL_MAPPING

        return dict(DEFAULT_OPENPIPE_LABEL_MAPPING)
    if name == "piiranha":
        from src.detection_bench.pii_detect.piiranha_detector import DEFAULT_PIIRANHA_LABEL_MAPPING

        return dict(DEFAULT_PIIRANHA_LABEL_MAPPING)
    if name == "pplx":
        from src.detection_bench.pii_detect.pplx_detector import DEFAULT_PPLX_LABEL_MAPPING

        return dict(DEFAULT_PPLX_LABEL_MAPPING)
    if name == "scrubadub":
        from src.detection_bench.pii_detect.scrubadub_detector import DEFAULT_SCRUBADUB_LABEL_MAPPING

        return dict(DEFAULT_SCRUBADUB_LABEL_MAPPING)
    return {}


def _normalize_vanilla_types(name: str, batches: list[list[dict]]) -> list[list[dict]]:
    """Map vanilla raw labels through the wrapper's own mapping so diffs isolate detection, not label naming.

    Without this every span-set diff would fail on e.g. upstream ``private_person`` vs. our ``PERSON``.
    """
    mapping = _wrapper_label_mapping(name)
    normalized = []
    for spans in batches:
        row = []
        for span in spans:
            raw = str(span.get("type", "")).upper()
            if name == "piiranha":
                from src.detection_bench.pii_detect.piiranha_detector import strip_piiranha_label

                raw = strip_piiranha_label(raw)
            row.append({**span, "type": mapping.get(raw, raw)})
        normalized.append(row)
    return normalized


def _vanilla_privasis_cleaner(texts: Sequence[str], device: str) -> list[str]:
    """Model-card transformers recipe: card prompt, max_new_tokens=4096, do_sample=False."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from src.detection_bench.pii_detect.privasis_cleaner import DEFAULT_SANITIZATION_INSTRUCTION

    tokenizer = AutoTokenizer.from_pretrained(PRIVASIS_CLEANER_MODEL)
    model = AutoModelForCausalLM.from_pretrained(PRIVASIS_CLEANER_MODEL, torch_dtype="auto", device_map=device)
    outputs = []
    for text in texts:
        prompt = (
            f"**Sanitization Instruction:**\n{DEFAULT_SANITIZATION_INSTRUCTION}\n"
            "Do not output any explanation or other comment than the sanitized text.\n\n"
            f"**Text to sanitize:**\n{text}\n\n"
            "**Sanitized Text:**"
        )
        messages = [{"role": "user", "content": prompt}]
        templated = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, enable_thinking=False, return_tensors="pt"
        )
        # transformers 5.x returns a BatchEncoding here; older versions return a bare tensor.
        input_ids = (templated["input_ids"] if hasattr(templated, "keys") else templated).to(model.device)
        with torch.inference_mode():
            generated = model.generate(input_ids, max_new_tokens=4096, do_sample=False)
        response = tokenizer.decode(generated[0][input_ids.shape[1] :], skip_special_tokens=True)
        if "Sanitized Text:" in response:
            response = response.split("Sanitized Text:")[-1]
        outputs.append(response.strip())
    return outputs


def _diff_spans(ours: list[dict], vanilla: list[dict]) -> dict:
    ours_keys = {_span_key(s["start"], s["end"], s["type"]) for s in ours}
    vanilla_keys = {_span_key(s["start"], s["end"], s["type"]) for s in vanilla}
    return {
        "n_ours": len(ours),
        "n_vanilla": len(vanilla),
        "exact_match": ours_keys == vanilla_keys,
        "only_ours": sorted(ours_keys - vanilla_keys),
        "only_vanilla": sorted(vanilla_keys - ours_keys),
    }


@app.command()
def run(
    detectors: str = typer.Option(",".join(ALL_DETECTORS), help="Comma-separated detector names."),
    device: str = typer.Option("cuda", help="Device for model-based detectors."),
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, help="Directory for JSON results."),
) -> None:
    """Run the side-by-side smoke audit and write per-detector JSON results."""
    os.environ.setdefault("OPF_MOE_TRITON", "0")
    samples = build_samples()
    texts = [s.text for s in samples]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "samples.json").write_text(json.dumps([asdict(s) for s in samples], indent=2))
    typer.echo(f"{len(samples)} samples; detectors: {detectors}")

    requested = tuple(name.strip() for name in detectors.split(",") if name.strip())
    for name in requested:
        typer.echo(f"=== {name} ===")
        if name == "privasis_cleaner":
            from src.detection_bench.pii_detect import get_detector

            cleaner = get_detector(name, device=device, backend="transformers")
            ours_texts = cleaner.scrub_batch(texts)
            vanilla_texts = _vanilla_privasis_cleaner(texts, device)
            records = [
                {
                    "sample_id": s.sample_id,
                    "ours": ours_text,
                    "vanilla": vanilla_text,
                    "identical": ours_text == vanilla_text,
                }
                for s, ours_text, vanilla_text in zip(samples, ours_texts, vanilla_texts)
            ]
        else:
            ours = _ours_spans(name, texts, device)
            if name == "presidio":
                vanilla = _vanilla_presidio(texts)
            elif name == "scrubadub":
                vanilla = _vanilla_scrubadub(texts)
            elif name == "piiranha":
                vanilla = _vanilla_piiranha(texts, device)
            elif name == "pplx":
                vanilla = _vanilla_pplx(texts, device)
            elif name == "privacy_filter":
                vanilla = _vanilla_privacy_filter(texts, device)
            elif name == "openpipe":
                vanilla = _vanilla_openpipe(texts)
            else:
                raise typer.BadParameter(f"Unknown detector: {name}")
            vanilla = _normalize_vanilla_types(name, vanilla)
            records = [
                {
                    "sample_id": s.sample_id,
                    "ours": ours_spans,
                    "vanilla": vanilla_spans,
                    "diff": _diff_spans(ours_spans, vanilla_spans),
                }
                for s, ours_spans, vanilla_spans in zip(samples, ours, vanilla)
            ]
            matches = sum(1 for r in records if r["diff"]["exact_match"])
            typer.echo(f"exact span-set match on {matches}/{len(records)} samples")
        (out_dir / f"{name}.json").write_text(json.dumps(records, indent=2))
        typer.echo(f"wrote {out_dir / f'{name}.json'}")


if __name__ == "__main__":
    app()
