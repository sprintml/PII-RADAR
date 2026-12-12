"""Post-build validation: re-assert every corpus invariant from the files on disk.

Reads `personas.json` + `documents.jsonl` back, writes `validation_report.json` next to them, and
reports failures as a list of human-readable strings (empty = pass).
"""

import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

from ..common.jsonl import read_jsonl
from ..common.labels import (
    ARTIFACT_PATTERNS,
    GOVERNMENT_ID_LABELS,
    GOVERNMENT_ID_NAMESPACE,
    UNIFIED_NAME_LABEL,
    UNIQUE_LABELS,
)
from ..common.value_patterns import has_artifacts

MAX_REPORTED_FAILURES = 50
# Anything bracket-shaped that survives filling: spaced variants, typo'd labels, other indices.
SUSPECT_PLACEHOLDER_RE = re.compile(r"\[[^\[\]]*(?:PLACEHOLDER|_\s*\d+)[^\[\]]*\]")
# Relaxed variant for offset-spliced texts, where bracketed handles like "[priya_78]" are legitimate.
PLACEHOLDER_WORD_RE = re.compile(r"\[[^\[\]]*PLACEHOLDER[^\[\]]*\]")


def load_corpus(out_dir: Path) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Read `personas.json` and `documents.jsonl` from a corpus directory."""
    personas = json.loads((out_dir / "personas.json").read_text(encoding="utf-8"))
    return personas, list(read_jsonl(out_dir / "documents.jsonl"))


def check_documents(documents: Sequence[Mapping[str, object]], strict_placeholders: bool = True) -> list[str]:
    """Span integrity, placeholder / artifact leaks, and global uniqueness checks.

    `strict_placeholders=False` (offset-spliced corpora) only rejects literal PLACEHOLDER residue.
    """
    placeholder_re = SUSPECT_PLACEHOLDER_RE if strict_placeholders else PLACEHOLDER_WORD_RE
    failures: list[str] = []
    sample_ids = [str(d["sample_id"]) for d in documents]
    if len(set(sample_ids)) != len(sample_ids):
        failures.append("duplicate sample_id values")
    texts = [str(d["text"]) for d in documents]
    if len(set(texts)) != len(texts):
        failures.append("duplicate document texts")

    for document in documents:
        text = str(document["text"])
        sample_id = document["sample_id"]
        if placeholder_re.search(text):
            failures.append(f"{sample_id}: placeholder leak")
        if has_artifacts(text, ARTIFACT_PATTERNS):
            failures.append(f"{sample_id}: artifact pattern in text")
        all_spans = sorted(
            [*document["spans"], *document.get("ignore_spans", [])], key=lambda s: (s["start"], s["end"])
        )
        for previous, current in zip(all_spans, all_spans[1:]):
            if previous["end"] > current["start"]:
                failures.append(f"{sample_id}: overlapping spans")
                break
        for span in all_spans:
            if text[span["start"]:span["end"]] != span["value"]:
                failures.append(f"{sample_id}: span/text mismatch at {span['start']}")
                break
        if not any(span["label"] == UNIFIED_NAME_LABEL for span in document["spans"]):
            failures.append(f"{sample_id}: no NAME span")
    return failures


def check_personas(
    personas: Sequence[Mapping[str, object]], documents: Sequence[Mapping[str, object]]
) -> list[str]:
    """Persona <-> document linkage and cross-persona uniqueness replay."""
    failures: list[str] = []
    docs_by_person: dict[int, list[Mapping[str, object]]] = {}
    for document in documents:
        docs_by_person.setdefault(int(document["person_id"]), []).append(document)

    names = [str(p["name"]) for p in personas]
    if len(set(names)) != len(names):
        failures.append("duplicate persona names")

    issued_by_namespace: dict[str, list[tuple[str, str]]] = {}
    for persona in personas:
        user_id = str(persona["user_id"])
        person_docs = docs_by_person.get(int(persona["person_id"]), [])
        if len(person_docs) != int(persona["n_documents"]):
            failures.append(f"{user_id}: n_documents mismatch")
        doc_labels = {label for doc in person_docs for label in doc["labels"]}
        if doc_labels != set(persona["covered_labels"]):
            failures.append(f"{user_id}: covered_labels does not match documents")
        name_parts = str(persona["name"]).split()
        for doc in person_docs:
            name_spans = [s for s in doc["spans"] if s["label"] == UNIFIED_NAME_LABEL]
            if not any(any(part in str(s["value"]) for part in name_parts) for s in name_spans):
                failures.append(f"{doc['sample_id']}: text does not name persona {user_id}")
        for label, value in dict(persona["pii_by_label"]).items():
            if label in UNIQUE_LABELS:
                namespace = GOVERNMENT_ID_NAMESPACE if label in GOVERNMENT_ID_LABELS else label
                issued_by_namespace.setdefault(namespace, []).append((user_id, str(value)))

    for namespace, issued in issued_by_namespace.items():
        # Substring-strict replay against one concatenated blob, so the scan is linear rather than pairwise.
        value_counts = Counter(value for _, value in issued)
        duplicated = sorted(value for value, count in value_counts.items() if count > 1)
        for value in duplicated[:5]:
            failures.append(f"{namespace}: value '{value}' issued to more than one persona")
        blob = "\x00" + "\x00".join(value for _, value in issued) + "\x00"
        for value, count in value_counts.items():
            if blob.count(value) > count:
                failures.append(f"{namespace}: value '{value}' is contained in another persona's value")
    return failures


def label_statistics(documents: Sequence[Mapping[str, object]]) -> dict[str, dict[str, int]]:
    """Per-label span counts and distinct-value counts across the corpus."""
    values_by_label: dict[str, list[str]] = {}
    for document in documents:
        for span in document["spans"]:
            values_by_label.setdefault(str(span["label"]), []).append(str(span["value"]))
    return {
        label: {"spans": len(values), "unique_values": len(set(values))}
        for label, values in sorted(values_by_label.items())
    }


def validate_corpus(out_dir: Path) -> dict[str, object]:
    """Run all checks on one corpus directory and write `validation_report.json`."""
    personas, documents = load_corpus(out_dir)
    metadata_path = out_dir / "metadata.json"
    source = ""
    if metadata_path.exists():
        source = str(json.loads(metadata_path.read_text(encoding="utf-8")).get("source", ""))
    strict_placeholders = source != "privasis"
    failures = [*check_documents(documents, strict_placeholders), *check_personas(personas, documents)]
    report = {
        "corpus_dir": str(out_dir),
        "n_personas": len(personas),
        "n_documents": len(documents),
        "n_failures": len(failures),
        "failures": failures[:MAX_REPORTED_FAILURES],
        "label_statistics": label_statistics(documents),
        "documents_per_persona": dict(sorted(Counter(int(p["n_documents"]) for p in personas).items())),
        "passed": not failures,
    }
    (out_dir / "validation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report
