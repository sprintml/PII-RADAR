# Metric subset extracted from pii_masker; see PROVENANCE.json.
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
NEMOTRON_TEST = 'nemotron_test'
PRIVASIS_ZERO_HARD = 'privasis_zero_hard'
PRIVASIS_ZERO_VANILLA = 'privasis_zero_vanilla'
PII_MASKING_300K_VALIDATION = 'pii_masking_300k_validation'
SPY_LEGAL = 'spy_legal'
SPY_MEDICAL = 'spy_medical'
FINER_TEST = 'finer_test'
REDACT_FULL = 'redact_full'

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
    expected_documents: int | None = None
    drop_nested_same_label: bool = False
    strip_label_prefix: bool = False
SPEC_BY_NAME: Mapping[str, BenchmarkSpec] = MappingProxyType({NEMOTRON_TEST: BenchmarkSpec(name=NEMOTRON_TEST, dataset='nemotron', data_type='test', repo_id='nvidia/Nemotron-PII', adapter='nemotron', taxonomy_key='nemotron', source='nemotron', adapter_kwargs={'split': 'test'}, expected_documents=100000), PRIVASIS_ZERO_HARD: BenchmarkSpec(name=PRIVASIS_ZERO_HARD, dataset='privasis_zero', data_type='hard', repo_id='nvidia/Privasis-Zero', adapter='privasis_zero', taxonomy_key='privasis_zero', source='privasis_zero', adapter_kwargs={'mode': 'spans', 'config': 'hard', 'split': 'test'}, expected_documents=1149, strip_label_prefix=True), PRIVASIS_ZERO_VANILLA: BenchmarkSpec(name=PRIVASIS_ZERO_VANILLA, dataset='privasis_zero', data_type='vanilla', repo_id='nvidia/Privasis-Zero', adapter='privasis_zero', taxonomy_key='privasis_zero', source='privasis_zero', adapter_kwargs={'mode': 'spans', 'config': 'vanilla', 'split': 'test'}, expected_documents=1042, strip_label_prefix=True), PII_MASKING_300K_VALIDATION: BenchmarkSpec(name=PII_MASKING_300K_VALIDATION, dataset='pii_masking_300k', data_type='validation', repo_id='ai4privacy/pii-masking-300k', adapter='openpii_upstream', taxonomy_key='pii_masking_300k', source='ai4privacy', adapter_kwargs={'repo_id': 'ai4privacy/pii-masking-300k', 'split': 'validation', 'file_glob': 'data/validation/*.jsonl', 'allow_patterns': ('data/validation/*', 'README.md')}, expected_documents=47728), SPY_LEGAL: BenchmarkSpec(name=SPY_LEGAL, dataset='spy', data_type='legal', repo_id='mks-logic/SPY', adapter='spy', taxonomy_key='spy', source='spy', adapter_kwargs={'config': 'legal_questions'}, expected_documents=4197), SPY_MEDICAL: BenchmarkSpec(name=SPY_MEDICAL, dataset='spy', data_type='medical', repo_id='mks-logic/SPY', adapter='spy', taxonomy_key='spy', source='spy', adapter_kwargs={'config': 'medical_consultations'}, expected_documents=4491), REDACT_FULL: BenchmarkSpec(name=REDACT_FULL, dataset='redact', data_type='full', repo_id='guneeshvats/REDACT-PII-Benchmark', adapter='redact', taxonomy_key='redact', source='redact', expected_documents=13427, drop_nested_same_label=True), FINER_TEST: BenchmarkSpec(name=FINER_TEST, dataset='finer', data_type='test', repo_id='nlpaueb/finer-139', adapter='finer', taxonomy_key='finer', source='finer', adapter_kwargs={'split': 'test'}, expected_documents=108378)})

# Benchmarks whose gold annotates a single person per document: SPY marks only the injected Faker persona, Privasis-Zero
# only the target profile's attributes. Every other person in the document -- the doctor referred to, the intake
# officer, the firm's switchboard -- carries real names, phones and e-mails that are left unannotated, and no
# `ignore_spans` cover them, so a scrubber that masks them is charged a false positive for being right. Precision (and
# therefore F1) on these four measures the gold's scope, not the scrubber; recall is unaffected. docs/benchmarks.md
# carries the passages.
SINGLE_PERSON_BENCHMARKS = frozenset({PRIVASIS_ZERO_HARD, PRIVASIS_ZERO_VANILLA, SPY_LEGAL, SPY_MEDICAL})
