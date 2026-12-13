"""The shared corpus build loop, its invariant checks, and the on-disk output format.

`build_corpus` round-robins a `PersonaSource` over the requested languages; `verify` asserts the
corpus invariants before anything is written; `write_corpus` adds a `metadata.json` recording how
the corpus was built and what it covers.
"""

import json
import subprocess
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import typer

from .cleaning import has_artifacts
from .constants import ARTIFACT_PATTERNS, DATA_UNIVERSE, UNIFIED_NAME_LABEL
from .personas import PersonaSource
from .pools import LanguagePool, cover_templates
from .spans import PLACEHOLDER_WORD_RE, SUSPECT_PLACEHOLDER_RE


# Month and day of the "as of" date the corpus builders derive birthdates from; the year is a CLI
# argument. Distinct from the validators' reference dates by design: each is its own "as of".
CORPUS_REFERENCE_MONTH_DAY = (8, 19)


def corpus_reference_date(year: int) -> date:
    return date(year, *CORPUS_REFERENCE_MONTH_DAY)


@dataclass
class BuildResult:
    """Everything one corpus run produced, before it is written to disk."""

    corpus_name: str
    source_name: str
    persona_records: list[dict[str, object]] = field(default_factory=list)
    document_records: list[dict[str, object]] = field(default_factory=list)
    personas_by_language: Counter[str] = field(default_factory=Counter)
    skipped: int = 0
    extra_metadata: dict[str, object] = field(default_factory=dict)


def build_corpus(
    corpus_name: str,
    source_name: str,
    pool_by_language: Mapping[str, LanguagePool],
    source: PersonaSource,
    n_personas: int,
    rng: np.random.Generator,
    max_template_uses: int = 1,
) -> BuildResult:
    """Round-robin the persona source over the languages until a stop condition is reached.

    `max_template_uses` > 1 re-opens a drained language's templates for another round, so a template
    is filled by at most that many personas while each round stays no-reuse.
    """
    result = BuildResult(corpus_name=corpus_name, source_name=source_name)
    # `next_persona` returning None does not retire a language, so a structurally unusable pool would
    # otherwise be offered the same turn forever; such languages are dropped before the round-robin.
    active_languages = [
        language for language in pool_by_language
        if source.language_usable(pool_by_language[language])
    ]
    for language in (language for language in pool_by_language if language not in active_languages):
        typer.echo(f"{language}: pool unusable for this persona source; language skipped entirely")
    refills_by_language: Counter[str] = Counter()
    cursor = 0
    while len(result.persona_records) < n_personas and active_languages and not source.exhausted():
        language = active_languages[cursor % len(active_languages)]
        pool = pool_by_language[language]
        draw = source.next_persona(pool, rng)
        if draw is None:
            result.skipped += 1
            continue
        documents = cover_templates(draw.value_by_label, pool, rng)
        if documents is None and refills_by_language[language] + 1 < max_template_uses:
            refills_by_language[language] += 1
            typer.echo(
                f"{language}: pool drained after {result.personas_by_language[language]:,} personas; "
                f"starting reuse round {refills_by_language[language] + 1}/{max_template_uses}"
            )
            pool.available[:] = True
            documents = cover_templates(draw.value_by_label, pool, rng)
        if documents is None:
            typer.echo(
                f"{language}: template pool exhausted after {result.personas_by_language[language]:,} personas"
            )
            active_languages.remove(language)
            result.skipped += 1
            continue
        persona_index = len(result.persona_records)
        covered = list(pool.target_labels)
        result.persona_records.append({
            "person_id": persona_index,
            "user_id": draw.user_id,
            "corpus": corpus_name,
            "language": pool.language,
            "script": pool.script,
            "name": draw.full_name,
            "n_documents": len(documents),
            "covered_labels": covered,
            "profile": draw.profile,
            "pii_by_label": {
                UNIFIED_NAME_LABEL: draw.full_name,
                **{label: draw.value_by_label[label] for label in sorted(covered) if label in draw.value_by_label},
            },
        })
        result.document_records.extend(
            {
                "sample_id": f"{corpus_name}:{draw.user_id}:{doc['doc_idx']:02d}",
                "user_id": draw.user_id,
                "person_id": persona_index,
                "corpus": corpus_name,
                "source": source_name,
                **doc,
            }
            for doc in documents
        )
        result.personas_by_language[language] += 1
        cursor += 1
    return result


class CorpusInvariantError(RuntimeError):
    """A built corpus violates an invariant `verify` is supposed to guarantee."""


def _require(condition: object, message: str) -> None:
    """The gate's assertion: a real `raise`, because `python -O` deletes an `assert`."""
    if not condition:
        raise CorpusInvariantError(message)


def verify(result: BuildResult, max_template_uses: int = 1, exact_cover: bool = True) -> None:
    """Check the corpus invariants: spans, cover, bounded reuse, and the persona <-> text link.

    `exact_cover=False` (Privasis corpora) lets a label recur across a persona's documents, always with
    the same value, while the union of document labels must still equal the persona's covered set.
    """
    personas, documents = result.persona_records, result.document_records
    if not personas:
        raise RuntimeError("no personas were built")
    docs_by_person: dict[int, list[Mapping[str, object]]] = {}
    for document in documents:
        docs_by_person.setdefault(int(document["person_id"]), []).append(document)

    use_counts = Counter(d["template_ref"] for d in documents)
    overused = {t: c for t, c in use_counts.items() if c > max_template_uses}
    _require(not overused, f"templates filled by more than {max_template_uses} personas: {overused}")
    # Even a reused template skeleton must yield distinct filled texts, or attribution is ambiguous.
    texts = [d["text"] for d in documents]
    _require(len(set(texts)) == len(texts), "a filled document text repeats across the corpus")
    sample_ids = [d["sample_id"] for d in documents]
    _require(len(set(sample_ids)) == len(sample_ids), "a sample_id repeats across the corpus")

    # Offset-spliced corpora only need the literal PLACEHOLDER check, since bracketed handles are legitimate there.
    placeholder_re = SUSPECT_PLACEHOLDER_RE if exact_cover else PLACEHOLDER_WORD_RE
    for document in documents:
        text = str(document["text"])
        _require(placeholder_re.search(text) is None, f"placeholder leak in {document['sample_id']}")
        _require(not has_artifacts(text, ARTIFACT_PATTERNS), f"artifact in {document['sample_id']}")
        spans = sorted(document["spans"], key=lambda s: s["start"])
        for previous, current in zip(spans, spans[1:]):
            _require(previous["end"] <= current["start"], f"overlapping spans in {document['sample_id']}")
        for span in spans:
            _require(
                text[span["start"]:span["end"]] == span["value"],
                f"span/text mismatch in {document['sample_id']}: {span}",
            )

    for persona in personas:
        person_docs = docs_by_person[int(persona["person_id"])]
        _require(
            len({d["template_ref"] for d in person_docs}) == len(person_docs),
            f"persona {persona['user_id']}: a template repeats within the persona",
        )
        labels = [label for doc in person_docs for label in doc["labels"]]
        if exact_cover:
            _require(len(labels) == len(set(labels)), f"persona {persona['user_id']}: a PII type repeats")
        _require(
            set(labels) == set(persona["covered_labels"]),
            f"persona {persona['user_id']}: incomplete cover",
        )
        _require(
            {d["language"] for d in person_docs} == {persona["language"]},
            f"persona {persona['user_id']}: documents span several languages",
        )
        name_parts = str(persona["name"]).split()
        for doc in person_docs:
            name_spans = [s for s in doc["spans"] if s["label"] == UNIFIED_NAME_LABEL]
            _require(name_spans, f"document {doc['sample_id']} has no NAME span")
            _require(
                any(any(part in str(span["value"]) for part in name_parts) for span in name_spans),
                f"document {doc['sample_id']} does not name persona {persona['user_id']}",
            )
    typer.echo(f"verified {len(personas):,} personas / {len(documents):,} documents")


def git_commit_hash() -> str | None:
    """Current repository commit, for provenance in metadata; None outside a repo."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def build_metadata(
    result: BuildResult,
    build_args: Mapping[str, object],
    pool_by_language: Mapping[str, LanguagePool] | None = None,
    extra: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Assemble the provenance / coverage record written next to the corpus files."""
    label_counts: Counter[str] = Counter()
    for document in result.document_records:
        label_counts.update(span["label"] for span in document["spans"])
    metadata: dict[str, object] = {
        "corpus": result.corpus_name,
        "source": result.source_name,
        "data_universe": DATA_UNIVERSE,
        "git_commit": git_commit_hash(),
        "build_args": dict(build_args),
        "n_personas": len(result.persona_records),
        "n_documents": len(result.document_records),
        "personas_by_language": dict(sorted(result.personas_by_language.items())),
        "skipped_persona_candidates": result.skipped,
        "span_counts_by_label": dict(sorted(label_counts.items())),
    }
    if pool_by_language is not None:
        metadata["covered_labels_by_language"] = {
            language: list(pool.target_labels) for language, pool in sorted(pool_by_language.items())
        }
    metadata.update(result.extra_metadata)
    if extra:
        metadata.update(extra)
    return metadata


def write_corpus(out_dir: Path, result: BuildResult, metadata: Mapping[str, object]) -> tuple[Path, Path]:
    """Write `personas.json`, `documents.jsonl` and `metadata.json`; returns the first two paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    personas_path = out_dir / "personas.json"
    documents_path = out_dir / "documents.jsonl"
    personas_path.write_text(
        json.dumps(result.persona_records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with documents_path.open("w", encoding="utf-8") as fh:
        for record in result.document_records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return personas_path, documents_path


def report(result: BuildResult, personas_path: Path, documents_path: Path) -> None:
    """Echo the run summary the corpus docs quote."""
    docs_per_persona = [int(p["n_documents"]) for p in result.persona_records]
    label_counts = Counter(len(p["covered_labels"]) for p in result.persona_records)
    typer.echo(
        f"wrote {len(result.persona_records):,} personas -> {personas_path}\n"
        f"wrote {len(result.document_records):,} documents -> {documents_path}\n"
        f"documents per persona: min {min(docs_per_persona)}, max {max(docs_per_persona)}\n"
        f"personas per language: {dict(result.personas_by_language.most_common())}\n"
        f"covered PII labels per persona: {dict(sorted(label_counts.items()))}"
    )
