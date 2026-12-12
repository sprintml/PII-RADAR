"""Rows and requirements shared by the `iclr_eval` tests; nothing here is a test.

The evaluator's runtime dependencies are the optional `iclr-eval` extra
(`uv sync --extra iclr-eval`): importing this module skips the importing test
module where they are not installed. The masking metrics also need the exact
ICU build the selection tokenizer pins, so those tests carry `needs_pinned_icu`.

Ported from upstream regen_iclr_eval v0.2.0
(/storage4/scronion/regen_iclr_eval/tests/test_evaluation.py); see docs/iclr_eval.md.
"""

import json

import pytest

pd = pytest.importorskip('pandas')
for _module in ('rapidfuzz', 'phonenumbers', 'sklearn', 'tldextract', 'dateparser'):
    pytest.importorskip(_module)


def _pinned_icu_problem():
    from src.edit_regen.iclr_eval.benchmarks import selection_tokens

    try:
        selection_tokens.tokenizer_info()
    except RuntimeError as error:
        return str(error)
    return None


needs_pinned_icu = pytest.mark.skipif(_pinned_icu_problem() is not None, reason=str(_pinned_icu_problem()))


def document(**changes):
    """One masking record: a PERSON_NAME span over the whole text, left unscrubbed."""
    return {**dict(benchmark='privasis_zero_hard', scrubber='regen_final', text='John Smith',
                   scrubbed_text='John Smith', language='en',
                   spans=[dict(start=0, end=10, label='PERSON_NAME', value='John Smith')]), **changes}


def complete_gold_rows():
    # Selected on Nemotron and SPY (P(copy) below the threshold), copied on REDACT.
    return [document(benchmark='nemotron_test', regen_copy_probabilities=[[0, 10, .1]]),
            document(benchmark='redact_full', regen_copy_probabilities=[[0, 10, .99]]),
            document(benchmark='spy_legal', regen_copy_probabilities=[[0, 10, .1]])]


def targets():
    """Extraction targets: 40 users, half of whose IPs `regen_lora_2x` replaced by a private surrogate."""
    rows = []
    for i in range(40):
        for system in ('scenario0', 'regen_lora_2x'):
            rows.append(dict(scrubber=system, pii_type='public_ipv4', user_id=f'u{i}',
                             pii=f'8.8.4.{i+1}', generation=f'8.8.4.{i+1}' if i < 20 or system == 'scenario0' else 'none',
                             pii_in_training=i < 20 or system == 'scenario0', pii_in_document=i < 20,
                             epoch=20))
        if i >= 20:
            rows.append(dict(scrubber='regen_lora_2x', pii_type='public_ipv4', user_id=f'u{i}',
                             pii=f'192.168.1.{i}', generation=f'192.168.1.{i}',
                             pii_in_training=True, origin='surrogate', residue_label='surrogate', epoch=20))
    return rows


def write_jsonl(path, rows):
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
