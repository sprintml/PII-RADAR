"""Span coverage of masked and replaced text (`cli.masking`, `benchmarks.mask_coverage`, `mask_coverage_sweep`)."""

import pytest

from tests.iclr_eval.builders import complete_gold_rows, document, needs_pinned_icu, pd  # skips without the iclr-eval extra
from src.edit_regen.iclr_eval.benchmarks import mask_coverage, selection
from src.edit_regen.iclr_eval.benchmarks.mask_coverage_sweep import POOLED_BENCHMARK, blank_incomplete_gold
from src.edit_regen.iclr_eval.cli import masking

# Every masking metric tokenizes with the pinned ICU word breaker.
pytestmark = needs_pinned_icu


def test_masking_gate_and_missing_evidence():
    rows = [document(regen_copy_probabilities=[[0, 10, .9]]), document()]
    high = masking(rows)['metrics'].iloc[0]
    low = masking(rows, threshold=.7)['metrics'].iloc[0]
    assert high.span_strict_recall_micro == 1
    assert low.span_strict_recall_micro == 0
    assert high.unavailable_documents == 1
    assert high.documents == 2 and high.scored_documents == 1
    assert high.input_gold_span == 2


def test_no_gold_false_positive_and_mask_replay():
    row = dict(benchmark='privasis_zero_hard', scrubber='privacy_filter', language='en',
               text='Hello John', scrubbed_text='[MASKED_PERSON] John', spans=[])
    score = masking([row])['metrics'].iloc[0]
    assert score.token_precision_micro == 0
    assert score.no_gold_documents == 1


def test_comparing_different_masking_populations_fails():
    left = document(regen_copy_probabilities=[[0, 10, .1]])
    right = {**left, 'scrubber': 'regen_lora_2x', 'text': 'Jane Smith'}
    with pytest.raises(ValueError, match='Mismatched input populations'):
        masking([left, right])


def test_masking_complete_gold_pool_and_incomplete_flag():
    metrics = masking(complete_gold_rows())['metrics']
    flags = dict(zip(metrics.benchmark, metrics.incomplete_gold))
    assert flags == {'nemotron_test': False, 'redact_full': False, 'spy_legal': True, POOLED_BENCHMARK: False}
    per_benchmark = metrics[metrics.benchmark.ne(POOLED_BENCHMARK)].set_index('benchmark')
    pooled = metrics[metrics.benchmark.eq(POOLED_BENCHMARK)]
    assert len(pooled) == 1
    pooled = pooled.iloc[0]
    complete = per_benchmark.loc[['nemotron_test', 'redact_full']]
    for column in (*mask_coverage.POOLED_COUNTS, 'documents', 'scored_documents'):
        assert pooled[column] == complete[column].sum()
    # SPY is left out of the pool: with it, two of three gold spans would be covered.
    assert pooled.span_tp == 1 and per_benchmark.at['spy_legal', 'span_tp'] == 1
    assert pooled.span_strict_recall_micro == .5
    assert pooled.token_precision_micro == 1
    # The metrics table keeps incomplete-gold precision and relies on the flag.
    assert per_benchmark.at['spy_legal', 'token_precision_micro'] == 1
    assert pd.isna(pooled.token_precision_macro)


def test_masking_pool_needs_every_complete_gold_benchmark():
    rows = complete_gold_rows()
    rows.append({**rows[0], 'scrubber': 'regen_lora_2x'})
    metrics = masking(rows)['metrics']
    pooled = metrics[metrics.benchmark.eq(POOLED_BENCHMARK)].set_index('scrubber')
    assert pooled.at['regen_final', 'span_strict_recall_micro'] == .5
    assert pd.isna(pooled.at['regen_lora_2x', 'span_strict_recall_micro'])
    assert pd.isna(pooled.at['regen_lora_2x', 'span_tp'])


def test_masking_only_incomplete_gold_has_no_pool():
    metrics = masking([document(regen_copy_probabilities=[[0, 10, .1]])])['metrics']
    assert list(metrics.benchmark) == ['privasis_zero_hard']
    assert metrics.incomplete_gold.all()


def test_sweep_blanks_incomplete_gold_precision_and_f1():
    metrics = masking(complete_gold_rows())['metrics']
    blank = blank_incomplete_gold(metrics).set_index('benchmark')
    spy, nemotron = blank.loc['spy_legal'], blank.loc['nemotron_test']
    for column in ('token_precision_micro', 'span_precision_micro', 'token_precision_macro', 'span_strict_f1_macro'):
        assert pd.isna(spy[column]) and nemotron[column] == 1
    assert spy.span_strict_recall_micro == 1 and spy.span_tp == 1


@pytest.mark.parametrize('intervals,expected', [
    # The given name and surname are the gold tokens; the lower-case particles are not scored.
    ([(0, 5), (12, 16)], dict(gold_token=2, token_full=2, span_full=1, token_tp=2, token_fp=0)),
    ([(6, 11)], dict(gold_token=2, token_full=0, span_full=0, token_tp=0, token_fp=0)),
])
def test_generic_words_inside_gold_are_not_scored(intervals, expected):
    text = 'Maria de la Cruz'
    record = dict(text=text, scrubbed_text=text, language='en',
                  spans=[dict(start=0, end=len(text), label='PERSON_NAME', value=text)])
    counts = mask_coverage.record_counts(record, 'privasis_zero_hard', None, selection.Selection(tuple(intervals), 'gate', True))
    assert {k: counts[k] for k in expected} == expected


def test_zero_evidence_counts_are_written_as_zero():
    # pii_masker writes every evidence count, 0 included; a run with only gated documents has 0 estimated/unavailable.
    score = masking([document(regen_copy_probabilities=[[0, 10, .9]])])['metrics'].iloc[0]
    for column in ('verified_documents', 'estimated_documents', 'unavailable_documents'):
        assert column in score.index and score[column] == score[column], column  # present and not NaN
    assert (score.verified_documents, score.estimated_documents, score.unavailable_documents) == (1, 0, 0)


@pytest.mark.parametrize('system', ['gemma4_e4b_replace', 'qwen38_27b_replace', 'shinrai_pii'])
def test_prompted_llm_rewriters_are_registered(system):
    # Without these entries they raised KeyError under claimed scope and were scored as maskers under pii/all.
    from src.edit_regen.iclr_eval.benchmarks import rewriter_eval, scope
    from src.edit_regen.iclr_eval.common.scrubber_names import is_rewrite_scrubber
    assert scope.claimed_kinds(system)
    assert is_rewrite_scrubber(system)
    assert system in rewriter_eval.LEDGER_REWRITERS
    assert 'llm_replacements' in selection.LEDGERS

