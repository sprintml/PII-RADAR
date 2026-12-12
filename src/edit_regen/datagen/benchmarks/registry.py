"""The table of external benchmarks: where each comes from and how the eval tables name it."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

NEMOTRON_TEST = "nemotron_test"
PRIVASIS_ZERO_HARD = "privasis_zero_hard"
PRIVASIS_ZERO_VANILLA = "privasis_zero_vanilla"
PII_MASKING_300K_VALIDATION = "pii_masking_300k_validation"
SPY_LEGAL = "spy_legal"
SPY_MEDICAL = "spy_medical"
FINER_TEST = "finer_test"
REDACT_FULL = "redact_full"
ALL = "all"

# A benchmark's `documents.jsonl` and its scrub outputs both live in a directory called `name`.
DOCUMENTS_FILENAME = "documents.jsonl"
METADATA_FILENAME = "metadata.json"


@dataclass(frozen=True)
class BenchmarkSpec:
    """One benchmark: the adapter that reads it and the `(dataset, data_type)` pair the tables show."""

    name: str
    dataset: str
    data_type: str
    repo_id: str
    adapter: str
    taxonomy_key: str
    source: str
    adapter_kwargs: Mapping[str, object] = field(default_factory=dict)
    # Reference counts from the upstream inventory (2026-09-03), used as a build sanity check.
    expected_documents: int | None = None
    # Drop a gold span strictly inside another span of the same eval label (REDACT re-annotates the
    # given and family name inside every full name), so one mention counts once.
    drop_nested_same_label: bool = False
    # Cut the ``Label: `` prefix off every gold span (Privasis-Zero annotates ``Date of Birth: 1959-06-20``), so
    # both tracks judge the value rather than the field label a scrubber never edits (`gold_prefix`).
    strip_label_prefix: bool = False


SPEC_BY_NAME: Mapping[str, BenchmarkSpec] = MappingProxyType(
    {
        NEMOTRON_TEST: BenchmarkSpec(
            name=NEMOTRON_TEST,
            dataset="nemotron",
            data_type="test",
            repo_id="nvidia/Nemotron-PII",
            adapter="nemotron",
            taxonomy_key="nemotron",
            source="nemotron",
            adapter_kwargs={"split": "test"},
            expected_documents=100_000,
        ),
        PRIVASIS_ZERO_HARD: BenchmarkSpec(
            name=PRIVASIS_ZERO_HARD,
            dataset="privasis_zero",
            data_type="hard",
            repo_id="nvidia/Privasis-Zero",
            adapter="privasis_zero",
            taxonomy_key="privasis_zero",
            source="privasis_zero",
            adapter_kwargs={"mode": "spans", "config": "hard", "split": "test"},
            expected_documents=1_149,
            strip_label_prefix=True,
        ),
        PRIVASIS_ZERO_VANILLA: BenchmarkSpec(
            name=PRIVASIS_ZERO_VANILLA,
            dataset="privasis_zero",
            data_type="vanilla",
            repo_id="nvidia/Privasis-Zero",
            adapter="privasis_zero",
            taxonomy_key="privasis_zero",
            source="privasis_zero",
            adapter_kwargs={"mode": "spans", "config": "vanilla", "split": "test"},
            expected_documents=1_042,
            strip_label_prefix=True,
        ),
        PII_MASKING_300K_VALIDATION: BenchmarkSpec(
            name=PII_MASKING_300K_VALIDATION,
            dataset="pii_masking_300k",
            data_type="validation",
            repo_id="ai4privacy/pii-masking-300k",
            adapter="openpii_upstream",
            taxonomy_key="pii_masking_300k",
            source="ai4privacy",
            adapter_kwargs={
                "repo_id": "ai4privacy/pii-masking-300k",
                "split": "validation",
                "file_glob": "data/validation/*.jsonl",
                "allow_patterns": ("data/validation/*", "README.md"),
            },
            expected_documents=47_728,
        ),
        SPY_LEGAL: BenchmarkSpec(
            name=SPY_LEGAL,
            dataset="spy",
            data_type="legal",
            repo_id="mks-logic/SPY",
            adapter="spy",
            taxonomy_key="spy",
            source="spy",
            adapter_kwargs={"config": "legal_questions"},
            expected_documents=4_197,
        ),
        SPY_MEDICAL: BenchmarkSpec(
            name=SPY_MEDICAL,
            dataset="spy",
            data_type="medical",
            repo_id="mks-logic/SPY",
            adapter="spy",
            taxonomy_key="spy",
            source="spy",
            adapter_kwargs={"config": "medical_consultations"},
            expected_documents=4_491,
        ),
        REDACT_FULL: BenchmarkSpec(
            name=REDACT_FULL,
            dataset="redact",
            data_type="full",
            repo_id="guneeshvats/REDACT-PII-Benchmark",
            adapter="redact",
            taxonomy_key="redact",
            source="redact",
            expected_documents=13_427,
            drop_nested_same_label=True,
        ),
        FINER_TEST: BenchmarkSpec(
            name=FINER_TEST,
            dataset="finer",
            data_type="test",
            repo_id="nlpaueb/finer-139",
            adapter="finer",
            taxonomy_key="finer",
            source="finer",
            adapter_kwargs={"split": "test"},
            expected_documents=108_378,
        ),
    }
)

BENCHMARK_NAMES = tuple(SPEC_BY_NAME)
# FiNER-139 is export-only (its scrub runs were cancelled), so the eval notebook skips it.
EVAL_BENCHMARK_NAMES = tuple(name for name in BENCHMARK_NAMES if name != FINER_TEST)

# Benchmarks whose gold annotates a single person per document: SPY marks only the injected Faker persona, Privasis-Zero
# only the target profile's attributes. Every other person in the document -- the doctor referred to, the intake
# officer, the firm's switchboard -- carries real names, phones and e-mails that are left unannotated, and no
# `ignore_spans` cover them, so a scrubber that masks them is charged a false positive for being right. Precision (and
# therefore F1) on these four measures the gold's scope, not the scrubber; recall is unaffected. docs/benchmarks.md
# carries the passages.
SINGLE_PERSON_BENCHMARKS = frozenset({PRIVASIS_ZERO_HARD, PRIVASIS_ZERO_VANILLA, SPY_LEGAL, SPY_MEDICAL})


def classify_benchmark_dir(dataset_dir: str) -> tuple[str, str] | None:
    """`(dataset, data_type)` for a `data/scrubbed/<dir>` that holds a benchmark, else None."""
    spec = SPEC_BY_NAME.get(dataset_dir)
    return (spec.dataset, spec.data_type) if spec is not None else None
