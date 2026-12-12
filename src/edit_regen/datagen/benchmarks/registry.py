"""The external PII benchmarks' names and the file each one's documents live in (`commands.length_check_templates`).

Subset of pii_masker's `src/benchmarks/registry.py` (commit 0cecc09); the full table (`BenchmarkSpec`,
`SPEC_BY_NAME`) is `iclr_eval.benchmarks.registry`, whose names below are identical.
"""

from __future__ import annotations

NEMOTRON_TEST = "nemotron_test"
PII_MASKING_300K_VALIDATION = "pii_masking_300k_validation"
SPY_LEGAL = "spy_legal"
SPY_MEDICAL = "spy_medical"
REDACT_FULL = "redact_full"

# A benchmark's `documents.jsonl` and its scrub outputs both live in a directory called `name`.
DOCUMENTS_FILENAME = "documents.jsonl"
