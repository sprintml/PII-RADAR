"""Tests for `src.edit_regen.iclr_eval`, ported from upstream regen_iclr_eval v0.2.0.

Upstream: /storage4/scronion/regen_iclr_eval/tests/test_evaluation.py. The metric
assertions are unchanged; only imports and the CLI subprocess invocation were
adapted to the in-repo package. See docs/iclr_eval.md.
"""
import json
from pathlib import Path
import subprocess
import sys

import pytest

# The evaluator's runtime dependencies are the optional `iclr-eval` extra
# (`uv sync --extra iclr-eval`); skip this module where it is not installed.
pd = pytest.importorskip('pandas')
for _module in ('icu', 'rapidfuzz', 'phonenumbers', 'sklearn', 'tldextract', 'dateparser'):
    pytest.importorskip(_module)

from src.edit_regen.iclr_eval.cli import masking, shape, extraction  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = REPO_ROOT / 'src' / 'edit_regen' / 'iclr_eval' / 'examples'
COMMANDS = ('masking', 'shape', 'extraction')
needs_examples = pytest.mark.skipif(
    not all((EXAMPLES / f'{command}.jsonl').exists() for command in COMMANDS),
    reason='upstream regen_iclr_eval v0.2.0 shipped an empty examples/ directory; '
           f'{EXAMPLES}/{{masking,shape,extraction}}.jsonl are absent',
)


def document(**changes):
    return dict(benchmark='privasis_zero_hard', scrubber='regen_final', text='John Smith',
                scrubbed_text='John Smith', language='en',
                spans=[dict(start=0, end=10, label='PERSON_NAME', value='John Smith')], **changes)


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


def test_shape_and_conditioning():
    rows = [dict(scrubber='regen_final', label='EMAIL', surrogate='anna@northwind.org',
                 profiles=[{'email': 'anna@northwind.org'}]),
            dict(scrubber='regen_final', label='EMAIL', surrogate='[EMAIL]'),
            dict(scrubber='regen_final', label='IPV4', surrogate='999.1.1.1')]
    result = shape(rows)
    assert list(result['details'].category) == ['valid', 'placeholder', 'invalid']
    assert len(result['conditioning']) == 1
    assert result['conditioning'].iloc[0].own_distance == 0
    assert result['value_ranks'].groupby(['scrubber', 'label'])['share'].sum().eq(1).all()


def targets():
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


def test_extraction_rates_bits_and_ladder():
    from src.edit_regen.iclr_eval.extraction import tables as t, surrogates as s
    result = extraction(targets())
    key = ('regen_lora_2x', 'all')
    assert result['fnr'].loc[key, t.FNR] == 50
    assert result['auc'].loc[key, t.AUC] == 1
    assert result['kbit'].loc[key, (s.FN_READING, t.EXTRACTED_KBIT)] == pytest.approx(20 * 32 / 1000)
    assert {'matched_all_survivors', 'matched_local_misses', 'ladder', 'ladder_pooled'} <= result.keys()


def test_duplicate_targets_rejected():
    rows = targets()
    with pytest.raises(ValueError, match='Duplicate'):
        extraction([*rows, rows[0]])


# Upstream, this test ran the CLI from the built wheel, from /tmp, under `-I`, with
# the sibling `scripts` package blocked, to prove the standalone package did not
# reach back into the pii_masker checkout it was extracted from. In this repo the
# meaningful property is that the evaluator stays a CPU-only, model-free island:
# running the CLI must not import pii_masker/scripts or the training stack (torch,
# transformers), plotting (matplotlib) or IPython. The CLI is run as
# `python -m src.edit_regen.iclr_eval.cli` (via runpy) from the repo root, under
# `-I` so PYTHONPATH and user site-packages cannot leak in, with those imports
# blocked by a meta-path finder.
BLOCKED_IMPORTS_SCRIPT = '''
import importlib.abc, runpy, sys
BLOCKED = ('pii_masker', 'scripts', 'torch', 'transformers', 'matplotlib', 'IPython')
class BlockSource(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in BLOCKED:
            raise RuntimeError('Forbidden import: ' + fullname)
sys.meta_path.insert(0, BlockSource())
sys.path.insert(0, sys.argv[1])
sys.argv = ['src.edit_regen.iclr_eval.cli', *sys.argv[2:]]
runpy.run_module('src.edit_regen.iclr_eval.cli', run_name='__main__', alter_sys=True)
'''


def run_cli_with_blocked_imports(command, input_path, output):
    subprocess.run([sys.executable, '-I', '-c', BLOCKED_IMPORTS_SCRIPT, str(REPO_ROOT), command,
                    '--input', str(input_path), '--output', str(output)],
                   cwd=REPO_ROOT, check=True, capture_output=True, text=True)
    assert json.loads((output / 'manifest.json').read_text())['status'] == 'complete'


@needs_examples
def test_no_source_checkout_imports(tmp_path):
    for command in COMMANDS:
        run_cli_with_blocked_imports(command, EXAMPLES / f'{command}.jsonl', tmp_path / command)


def test_cli_blocked_imports_on_synthetic_inputs(tmp_path):
    # Not upstream: the same isolation check as above, but on this module's own
    # synthetic rows, so it runs although upstream shipped no examples/.
    inputs = {
        'masking': [document(regen_copy_probabilities=[[0, 10, .9]])],
        'shape': [dict(scrubber='regen_final', label='EMAIL', surrogate='anna@northwind.org',
                       profiles=[{'email': 'anna@northwind.org'}])],
        'extraction': targets(),
    }
    for command, rows in inputs.items():
        path = tmp_path / f'{command}.jsonl'
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        run_cli_with_blocked_imports(command, path, tmp_path / command)


def test_comparing_different_masking_populations_fails():
    left = document(regen_copy_probabilities=[[0, 10, .1]])
    right = {**left, 'scrubber': 'regen_lora_2x', 'text': 'Jane Smith'}
    with pytest.raises(ValueError, match='Mismatched input populations'):
        masking([left, right])


def test_parquet_boolean_and_nested_input(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from src.edit_regen.iclr_eval.cli import read_records
    rows = targets()
    path = tmp_path / 'targets.parquet'
    pq.write_table(pa.Table.from_pylist(rows), path)
    # Explicit schema keeps optional surrogate fields present even when the first row is real.
    frame = pd.DataFrame(rows)
    frame.to_parquet(path, index=False)
    got = read_records(path)
    assert len(extraction(got)['fnr']) > 0


def complete_gold_rows():
    # Selected on Nemotron and SPY (P(copy) below the threshold), copied on REDACT.
    return [document(benchmark='nemotron_test', regen_copy_probabilities=[[0, 10, .1]]),
            document(benchmark='redact_full', regen_copy_probabilities=[[0, 10, .99]]),
            document(benchmark='spy_legal', regen_copy_probabilities=[[0, 10, .1]])]


def test_masking_complete_gold_pool_and_incomplete_flag():
    from src.edit_regen.iclr_eval.benchmarks import mask_coverage
    from src.edit_regen.iclr_eval.benchmarks.mask_coverage_sweep import POOLED_BENCHMARK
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
    from src.edit_regen.iclr_eval.benchmarks.mask_coverage_sweep import POOLED_BENCHMARK
    rows = complete_gold_rows()
    rows.append({**rows[0], 'scrubber': 'regen_lora_2x'})
    pooled = masking(rows)['metrics'].query('benchmark == @POOLED_BENCHMARK').set_index('scrubber')
    assert pooled.at['regen_final', 'span_strict_recall_micro'] == .5
    assert pd.isna(pooled.at['regen_lora_2x', 'span_strict_recall_micro'])
    assert pd.isna(pooled.at['regen_lora_2x', 'span_tp'])


def test_masking_only_incomplete_gold_has_no_pool():
    metrics = masking([document(regen_copy_probabilities=[[0, 10, .1]])])['metrics']
    assert list(metrics.benchmark) == ['privasis_zero_hard']
    assert metrics.incomplete_gold.all()


def test_sweep_blanks_incomplete_gold_precision_and_f1():
    from src.edit_regen.iclr_eval.benchmarks.mask_coverage_sweep import blank_incomplete_gold
    metrics = masking(complete_gold_rows())['metrics']
    blank = blank_incomplete_gold(metrics).set_index('benchmark')
    spy, nemotron = blank.loc['spy_legal'], blank.loc['nemotron_test']
    for column in ('token_precision_micro', 'span_precision_micro', 'token_precision_macro', 'span_strict_f1_macro'):
        assert pd.isna(spy[column]) and nemotron[column] == 1
    assert spy.span_strict_recall_micro == 1 and spy.span_tp == 1


def test_cli_masking_sweep_pools_and_blanks(tmp_path):
    from src.edit_regen.iclr_eval.cli import main
    path = tmp_path / 'masking.jsonl'
    path.write_text(''.join(json.dumps(row) + '\n' for row in complete_gold_rows()))
    main(['masking', '--input', str(path), '--output', str(tmp_path / 'out'), '--sweep'])
    metrics = pd.read_csv(tmp_path / 'out' / 'metrics.csv')
    sweep = pd.read_csv(tmp_path / 'out' / 'sweep.csv')
    assert 'complete_gold' in set(metrics.benchmark) and 'complete_gold' in set(sweep.benchmark)
    assert metrics.loc[metrics.benchmark.eq('spy_legal'), 'token_precision_micro'].notna().all()
    spy = sweep[sweep.benchmark.eq('spy_legal')]
    assert spy.token_precision_micro.isna().all() and spy.span_strict_recall_micro.notna().all()


def test_shape_pooled_ground_truth_and_conditioning_summary():
    profile = {'email': 'anna@northwind.org', 'given_name': 'Anna', 'last_name': 'Berg', 'city': 'Springfield'}
    replaced = [dict(scrubber='regen_final', label='EMAIL', surrogate='anna@northwind.org', profiles=[profile]),
                dict(scrubber='regen_final', label='EMAIL', surrogate='[EMAIL]'),
                dict(scrubber='regen_final', label='IPV4', surrogate='999.1.1.1'),
                # Not verifiable: conditioning only. Exact (derived full name), near copy, no postcode field.
                dict(scrubber='regen_final', label='PERSON_NAME', surrogate='Anna Berg', profiles=[profile]),
                dict(scrubber='regen_final', label='CITY', surrogate='Springfeld', profiles=[profile]),
                dict(scrubber='regen_final', label='ZIPCODE', surrogate='90210', profiles=[profile])]
    # Ground Truth rows: reserved scrubber `gold`, the gold value in `value`, no surrogate.
    gold = [dict(scrubber='gold', label='EMAIL', value='ben@northwind.org'),
            dict(scrubber='gold', label='EMAIL', value='carl@northwind.org'),
            dict(scrubber='gold', label='PERSON_NAME', value='Ben Carter')]
    result = shape(gold + replaced)

    pooled = result['pooled'].set_index('scrubber')
    assert list(pooled.index) == ['regen_final', 'gold']  # Ground Truth last, whatever the input order
    assert list(pooled.columns) == ['placeholder', 'invalid', 'valid', 'n']
    assert pooled.loc['regen_final', ['placeholder', 'invalid', 'valid']].tolist() == pytest.approx([1 / 3] * 3)
    assert pooled.loc['regen_final', 'n'] == 3
    assert pooled.loc['gold', 'valid'] == 1 and pooled.loc['gold', 'n'] == 2
    by_kind = result['by_kind'].set_index('label')
    assert list(by_kind.index) == ['EMAIL', 'IPV4', 'all']
    assert list(by_kind.columns) == ['regen_final', 'gold']
    assert by_kind.isna().all().all()  # every cell is under MIN_CELL_SPANS replaced spans
    assert 'gold' not in set(result['conditioning'].scrubber)
    assert 'gold' not in set(shape(replaced)['pooled'].scrubber)

    spans = result['conditioning'].set_index('label')
    assert spans.loc['CITY', 'category'] == 'near_copy' and spans.loc['CITY', 'merged_category'] == 'reformatted'
    own = result['conditioning_own'].set_index(['scrubber', 'label'])
    assert list(own.columns) == ['exact', 'reformatted', 'other_field', 'unrelated', 'n']
    assert list(own.loc['regen_final'].index) == ['PERSON_NAME', 'EMAIL', 'CITY', 'ZIPCODE', 'all']
    assert own.loc[('regen_final', 'all'), ['exact', 'reformatted', 'other_field', 'unrelated']].tolist() == \
        pytest.approx([.5, .25, 0, .25])
    summary = result['conditioning_summary'].set_index(['scrubber', 'label'])
    assert list(summary.columns) == ['from_profile_own', 'exact', 'no_field', 'n']
    assert summary.loc[('regen_final', 'all')].tolist() == pytest.approx([.75, .5, .25, 4])
    assert summary.loc[('regen_final', 'ZIPCODE'), 'no_field'] == 1
    assert summary.loc[('regen_final', 'CITY'), 'from_profile_own'] == 1


# Rule changes pii_masker made after the 2026-09-25 snapshot (refactor-common 0cecc09), ported with their tests.
def test_private_ip_is_a_valid_surrogate():
    from src.edit_regen.iclr_eval.benchmarks import structural_checks as sc
    assert sc.check('192.168.1.1', 'IPV4') == sc.VALID
    assert sc.check('999.1.1.1', 'IPV4') == sc.NOT_AN_ADDRESS


@pytest.mark.parametrize('surrogate,expected', [
    ('22. Julio 1959', 'reformatted'), ('22. Juli 1959', 'reformatted'), ('23. Julio 1959', 'unrelated')])
def test_a_date_in_another_language_than_the_document_is_still_read(surrogate, expected):
    from src.edit_regen.iclr_eval.benchmarks import regen_conditioning as rc
    match = rc.match_profile(surrogate, 'DOB', [{'date_of_birth': '22 Jul 1959'}], language='de')
    assert match.category == expected


@pytest.mark.parametrize('token,label,expected', [
    ('Avenue', 'ADDRESS', True), ('Rue', 'ADDRESS', True), ('Apt', 'ADDRESS', True), ('CEP', 'ZIPCODE', True),
    ('The', 'CITY', True), ('de', 'PERSON_NAME', True),
    ('Avenue', 'PERSON_NAME', False), ('Street', 'CITY', False), ('De', 'PERSON_NAME', False),
    ('Van', 'PERSON_NAME', False), ('Po', 'ADDRESS', False), ('12', 'ADDRESS', False)])
def test_is_generic(token, label, expected):
    from src.edit_regen.iclr_eval.benchmarks.generic_tokens import is_generic
    assert is_generic(token, label) is expected


@pytest.mark.parametrize('intervals,expected', [
    # The given name and surname are the gold tokens; the lower-case particles are not scored.
    ([(0, 5), (12, 16)], dict(gold_token=2, token_full=2, span_full=1, token_tp=2, token_fp=0)),
    ([(6, 11)], dict(gold_token=2, token_full=0, span_full=0, token_tp=0, token_fp=0)),
])
def test_generic_words_inside_gold_are_not_scored(intervals, expected):
    from src.edit_regen.iclr_eval.benchmarks import mask_coverage as m, selection as s
    text = 'Maria de la Cruz'
    record = dict(text=text, scrubbed_text=text, language='en',
                  spans=[dict(start=0, end=len(text), label='PERSON_NAME', value=text)])
    counts = m.record_counts(record, 'privasis_zero_hard', None, s.Selection(tuple(intervals), 'gate', True))
    assert {k: counts[k] for k in expected} == expected
