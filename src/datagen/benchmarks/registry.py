"""The external PII benchmarks' names and the file each one's documents live in (`commands.length_check_templates`)."""

from __future__ import annotations

NEMOTRON_TEST = "nemotron_test"
PII_MASKING_300K_VALIDATION = "pii_masking_300k_validation"
SPY_LEGAL = "spy_legal"
SPY_MEDICAL = "spy_medical"
REDACT_FULL = "redact_full"

# A benchmark's `documents.jsonl` and its scrub outputs both live in a directory called `name`.
DOCUMENTS_FILENAME = "documents.jsonl"
