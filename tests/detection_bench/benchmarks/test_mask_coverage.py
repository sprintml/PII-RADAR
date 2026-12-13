import gzip
import json
import math

import pytest

from src.detection_bench.benchmarks import mask_coverage as m, selection as s, replacement as r
from src.detection_bench.benchmarks.generic_tokens import (
    COUNT_GENERIC_WORDS, GENERIC_WORDS_ENV, IGNORE_GENERIC_WORDS)


@pytest.fixture
def ignore_generic_words(monkeypatch):
    """Score under the `ignore` generic-word policy (the ablation and checkpoint tables' rule)."""
    monkeypatch.setenv(GENERIC_WORDS_ENV, IGNORE_GENERIC_WORDS)


def doc(text='John Smith', spans=None, **extra):
    return dict(text=text, scrubbed_text=text, language='en',
                spans=[dict(start=a, end=b, label=label, value=text[a:b])
                       for a, b, label in (spans if spans is not None else [(0, 10, 'PERSON_NAME')])], **extra)


def score(record, intervals):
    return m.record_counts(record, 'privasis_zero_hard', None, s.Selection(tuple(intervals), 'gate', True))


@pytest.mark.parametrize('intervals,token,span', [([(0, 4)], 1, 0), ([(5, 10)], 1, 0), ([(0, 4), (5, 10)], 2, 1)])
def test_name(intervals, token, span):
    c = score(doc(), intervals)
    assert c['gold_token'] == 2
    assert c['token_full'] == token and c['span_full'] == span
    assert c['span_overlap'] == 1


def test_partial_token_precision_is_separate():
    c = score(doc(), [(0, 2)])
    assert (c['token_tp'], c['token_full'], c['token_partial'], c['token_fn']) == (1, 0, 1, 2)
    rates = m.rates(c)
    assert rates['token_precision'] == 1
    assert rates['token_strict_recall'] == 0
    assert rates['token_relaxed_recall'] == .5


@pytest.mark.usefixtures('ignore_generic_words')
@pytest.mark.parametrize('components', [False, True])
def test_address_and_copied_london(components):
    text = '208-864 Baker Street London NW1 6XE'
    bounds = [(0, 7), (8, 20), (21, 27), (28, 35)] if components else [(0, len(text))]
    record = doc(text, [(a, min(b, len(text)), 'ADDRESS') for a, b in bounds])
    c = m.record_counts(record, 'nemotron_test', None, s.Selection(((0, 20), (28, len(text))), 'gate', True))
    assert c['gold_token'] == 6  # 208, 864, Baker, London, NW1, 6XE; `Street` is a generic word
    assert c['token_full'] == 5 and c['token_fn'] == 1
    assert c['span_full'] == (3 if components else 0)


FRANC = 'Send it to Franc avenue please.'


def nemotron(record, intervals):
    # Nemotron keeps CITY and ADDRESS gold (Privasis retires both), so the generic-word tests score through it.
    return m.record_counts(record, 'nemotron_test', None, s.Selection(tuple(intervals), 'gate', True))


@pytest.mark.usefixtures('ignore_generic_words')
@pytest.mark.parametrize('intervals,expected', [
    # Masking the street name alone covers the address: the copied `avenue` is no gold.
    ([(11, 16)], dict(span_tp=1, span_fp=0, span_full=1, token_tp=1, token_fp=0, gold_token=1, token_full=1)),
    # Masking the street-type word alone removes nothing: no hit, no false positive.
    ([(17, 23)], dict(span_tp=0, span_fp=0, span_full=0, span_overlap=0, token_tp=0, token_fp=0, gold_token=1)),
    ([(11, 23)], dict(span_tp=1, span_fp=0, span_full=1, token_tp=1, token_fp=0, gold_token=1, token_full=1)),
])
def test_street_type_words_inside_an_address_are_not_scored(intervals, expected):
    counts = nemotron(doc(FRANC, [(11, 23, 'ADDRESS')]), intervals)
    assert {k: counts[k] for k in expected} == expected


@pytest.mark.usefixtures('ignore_generic_words')
def test_function_words_inside_gold_are_not_scored_but_stay_false_positives_outside():
    text = 'Ask the clerk in The Hague about Rue de la Paix.'
    city, street = text.index('The Hague'), text.index('Rue de la Paix')
    record = doc(text, [(city, city + 9, 'CITY'), (street, street + 14, 'ADDRESS')])
    hague, paix = text.index('Hague'), text.index('Paix')
    counts = nemotron(record, [(hague, hague + 5), (paix, paix + 4)])
    assert (counts['gold_span'], counts['gold_token'], counts['span_full'], counts['token_full']) == (2, 2, 2, 2)
    # The `the` before `clerk` is clean text: selecting it is still a false positive.
    article = text.index('the clerk')
    counts = nemotron(record, [(article, article + 3)])
    assert (counts['span_fp'], counts['token_fp'], counts['span_tp']) == (1, 1, 0)


@pytest.mark.usefixtures('ignore_generic_words')
def test_name_particles_are_generic_only_in_lower_case():
    text = 'Maria de la Cruz met Nguyen Van An and Picabo Street.'
    spans = [(0, 16, 'PERSON_NAME'), (21, 34, 'PERSON_NAME'), (39, 52, 'PERSON_NAME')]
    counts = nemotron(doc(text, spans), [(0, 5), (12, 16), (21, 27), (39, 45)])
    # `de la` drop out of the first name; `Van An` stay gold, and so does the surname `Street` (no address).
    assert counts['gold_token'] == 2 + 3 + 2
    assert (counts['span_full'], counts['token_full']) == (1, 4)


@pytest.mark.usefixtures('ignore_generic_words')
def test_gold_span_of_generic_words_only_is_dropped():
    counts = nemotron(doc('Turn into the Street now', [(10, 20, 'ADDRESS')]), [(10, 20)])
    assert (counts['gold_span'], counts['gold_token'], counts['span_tp'], counts['span_fp'], counts['token_fp']) == \
        (0, 0, 0, 0, 0)


@pytest.mark.parametrize('policy,expected', [
    # Every gold word is gold: the unselected `avenue` is a missed token, so the address is only overlapped.
    (COUNT_GENERIC_WORDS, dict(gold_span=1, gold_token=2, span_full=0, span_overlap=1, token_full=1, token_fn=1,
                               token_tp=1, token_fp=0, span_tp=1, span_fp=0)),
    # `avenue` is a street-type word scored like an ignored region: masking `Franc` covers the address.
    (IGNORE_GENERIC_WORDS, dict(gold_span=1, gold_token=1, span_full=1, span_overlap=1, token_full=1, token_fn=0,
                                token_tp=1, token_fp=0, span_tp=1, span_fp=0)),
])
def test_generic_word_policy_decides_whether_an_unselected_street_type_word_is_a_strict_miss(
        monkeypatch, policy, expected):
    monkeypatch.setenv(GENERIC_WORDS_ENV, policy)
    counts = nemotron(doc(FRANC, [(11, 23, 'ADDRESS')]), [(11, 16)])
    assert {k: counts[k] for k in expected} == expected


def test_count_is_the_default_generic_word_policy(monkeypatch):
    monkeypatch.delenv(GENERIC_WORDS_ENV, raising=False)
    default = nemotron(doc(FRANC, [(11, 23, 'ADDRESS')]), [(11, 16)])
    monkeypatch.setenv(GENERIC_WORDS_ENV, COUNT_GENERIC_WORDS)
    assert default == nemotron(doc(FRANC, [(11, 23, 'ADDRESS')]), [(11, 16)])
    assert default['span_full'] == 0


def test_punctuation_marks_ignored_and_outside_gold():
    record = doc('Jose\u0301, Smith! clean ignored', [(0, 12, 'PERSON_NAME')],
                 ignore_spans=[dict(start=20, end=27)])
    c = score(record, [(0, 4), (7, 12), (14, 19), (20, 27)])
    assert c['token_partial'] == 1 and c['span_full'] == 0
    assert c['token_fp'] == 1
    c = score(record, [(0, 5), (7, 12)])
    assert c['span_full'] == 1 and c['token_full'] == 2


def test_repeated_values_and_scope():
    record = doc('John Smith met John Smith', [(0, 10, 'PERSON_NAME')])
    c = score(record, [(15, 25)])
    assert c['token_full'] == 0 and c['token_fp'] == 2
    c = m.record_counts(record, 'privasis_zero_hard', set(), s.Selection(((0, 10),), 'gate', True))
    assert c['token_fp'] == 0 and c['gold_token'] == 0


@pytest.mark.parametrize('output', ['[MASKED_PERSON] Smith', 'Alex Smith', 'John Smith'])
def test_gate_independent_of_output(output):
    record = doc(radar_copy_probabilities=[[0, 4, .89], [5, 10, .9]])
    record['scrubbed_text'] = output
    evidence = s.reconstruct(record, 'radar', copy_threshold=.9, scoring_policy='mask_coverage')
    assert evidence.verified
    assert m.record_counts(record, 'privasis_zero_hard', None, evidence) == score(doc(), [(0, 4)])


@pytest.mark.parametrize('gate', [None, 'bad', [[0, 99, .1]], [[0, 4, float('nan')]]])
def test_unavailable_gate_never_uses_ledger_or_diff(gate):
    record = doc(radar_copy_probabilities=gate, radar_replacements=[dict(original='John', replacement='Alex')])
    record['scrubbed_text'] = 'Alex Smith'
    selection = s.reconstruct(record, 'radar', scoring_policy='mask_coverage', copy_threshold=.9)
    assert not selection.verified and selection.evidence == 'unavailable' and not selection.intervals


def test_mask_and_ledger_renderings():
    for output, system, extra in [('[MASKED_PERSON] Smith', 'privacy_filter', {}),
                                  ('Alex Smith', 'openpipe_radar', {'openpipe_replacements': [dict(original='John', replacement='Alex')]}),
                                  ('John Smith', 'openpipe_radar', {'openpipe_replacements': [dict(original='John', replacement='John')]})]:
        record = doc(**extra)
        record['scrubbed_text'] = output
        evidence = s.reconstruct(record, system, scoring_policy='mask_coverage')
        assert evidence.verified
        assert m.record_counts(record, 'privasis_zero_hard', None, evidence) == score(doc(), [] if output == record['text'] else [(0, 4)])


def test_cache_population_and_tables(tmp_path):
    folder = tmp_path / 'privasis_zero_hard'
    folder.mkdir()
    path = folder / 'documents.radar.jsonl'
    records = [doc(radar_copy_probabilities=[[0, 4, .1]]), doc()]
    path.write_text(''.join(json.dumps(d) + '\n' for d in records))
    result = s.evaluate_file(path, cache_dir=tmp_path / 'cache', scoring_policy='mask_coverage')
    old = s.evaluate_file(path, cache_dir=tmp_path / 'cache', scoring_policy='entity_replacement', mode='replacement')
    assert result['records_path'] != old['records_path']
    assert result['records'] == {'verified': 1, 'unavailable': 1}
    frame, coverage = r.full_population([result], scope_policy='per_scrubber')
    assert frame.iloc[0].token_strict_recall_micro == .5
    assert coverage.iloc[0].gold_token == 4
    assert coverage.iloc[0].verified_gold_token_share == .5
    assert coverage.iloc[0].unavailable_documents == 1
    assert m.tables(frame, ['radar'])
    with pytest.raises(ValueError, match='Masking tables'):
        m.tables(frame.assign(scoring_policy='entity_replacement_v1'), ['radar'])
    with gzip.open(result['records_path'], 'rt') as stream:
        rows = [json.loads(line) for line in stream]
    assert len(rows) == 2 and rows[1]['track'] == 'unavailable'


def test_averaging_retains_no_gold_false_positives():
    counts = [score(doc(), [(0, 4)]), score(doc(), []), score(doc('Hello', []), [(0, 5)])]
    result = m.aggregate(counts)
    assert result['scored_documents'] == 3 and result['excluded_no_gold_documents'] == 0
    assert result['scored_gold_documents'] == 2 and result['no_gold_documents'] == 1
    assert result['token_precision_micro'] == .5 and result['token_precision_macro'] == pytest.approx(1 / 3)
    assert result['token_strict_recall_macro'] == .25
    assert result['token_strict_f1_macro'] == pytest.approx(1 / 3)
    assert result['token_strict_recall_micro'] == .25
    assert math.isnan(m.aggregate([])['token_precision_micro'])


def test_prefix_cleanup_is_preserved():
    record = doc('Dr. John Smith', [(0, 14, 'PERSON_NAME')])
    counts = score(record, [(4, 8), (9, 14)])
    assert counts['gold_token'] == 2 and counts['span_full'] == 1


def test_missing_gate_does_not_read_output_diff(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('Mask coverage must not estimate output edits')
    monkeypatch.setattr(s, 'estimate_edits', forbidden)
    for gate in (None, 'invalid'):
        evidence = s.reconstruct(doc(radar_copy_probabilities=gate), 'radar', scoring_policy='mask_coverage')
        assert evidence.evidence == 'unavailable'
    record = doc()
    record['scrubbed_text'] = 'Alex Smith'
    assert s.reconstruct(record, 'privacy_filter', scoring_policy='mask_coverage').evidence == 'unavailable'


def test_generated_profiles_never_change_gold():
    record = doc(radar_profiles=[{'name': 'Alex Carter', 'address': 'London'}])
    assert score(record, [(0, 4)]) == score(doc(), [(0, 4)])


def test_empty_gate_is_verified_and_gate_needs_no_decoder_output():
    record = doc(radar_copy_probabilities=[])
    del record['scrubbed_text']
    evidence = s.reconstruct(record, 'radar', scoring_policy='mask_coverage')
    assert evidence.verified and not evidence.intervals


def test_population_mismatch_and_cli_summary(tmp_path):
    results = []
    for benchmark in ['privasis_zero_hard']:
        folder = tmp_path / benchmark
        folder.mkdir()
        for system, count in [('radar', 1), ('radar_lora64', 2)]:
            path = folder / f'documents.{system}.jsonl'
            path.write_text((json.dumps(doc(radar_copy_probabilities=[[0, 4, .1]])) + '\n') * count)
            results.append(s.evaluate_file(path, cache_dir=tmp_path / 'cache', scoring_policy='mask_coverage'))
    with pytest.raises(ValueError, match='Mismatched input populations'):
        r.full_population(results, scope_policy='per_scrubber')
    frame = s.summary_frame(results)
    assert frame.token_strict_recall_micro.eq(.5).all()
    assert frame.total_gold_token.tolist() == [2, 4]
    assert all(m.included_system(s) for s in ['anonymizer_4b', 'privasis_cleaner_4b_replace'])
    assert m.included_system('radar')


def test_micro_table_mode_and_f1():
    import pandas as pd
    counts = score(doc(), [(0, 2)])
    frame = pd.DataFrame([dict(benchmark='test', scrubber='radar', scoring_policy=m.POLICY,
                               **m.aggregate([counts]))])
    strict = m.tables(frame, ['radar'])
    overlap = m.tables(frame, ['radar'], mode='overlap')
    assert set(strict) == {*m.LEVELS, 'precision', 'recall', 'f1'}
    assert 'Token-level masking coverage' in strict['token']
    # Benchmarks are column groups over Recall and F1; the systems are the rows.
    assert r'\multicolumn{3}{c}{\textbf{test}}' in strict['token']
    assert r'\textbf{Precision} & \textbf{Recall} & \textbf{F1}' in strict['token']
    for metric in ('precision', 'recall', 'f1'):
        assert r'\multicolumn{2}{c}{\textbf{test}}' in strict[metric]
        assert r'\textbf{Span} & \textbf{Token}' in strict[metric]
    assert strict['token'].rstrip().splitlines()[-4].startswith('radar & ')
    assert 'strict mode' in strict['token'] and 'overlap mode' in overlap['token']
    assert '0.667' in overlap['token']  # precision=1, overlap recall=1/2
    assert '0.667' not in strict['token']  # strict recall=0
    with pytest.raises(ValueError, match='mode'):
        m.tables(frame, ['radar'], mode='invalid')
    empty = frame.assign(token_precision_micro=math.nan, token_strict_recall_micro=0)
    assert 'nan' not in m.tables(empty, ['radar'])['token']


def test_shape_notebook_is_independent():
    from src.detection_bench.commands._build_benchmark_eval_nb import build
    from src.detection_bench.commands._build_benchmark_shape_eval_nb import build as build_shape
    masking = '\n'.join(''.join(c['source']) for c in build()['cells'])
    shape = '\n'.join(''.join(c['source']) for c in build_shape()['cells'])
    assert "COVERAGE_MODE = 'strict'" in masking
    # The builder generates the executed paper notebook, which has no cross-benchmark section.
    assert 'mask_coverage.cross_benchmark(' not in masking and 'cross_benchmark' not in shape
    assert masking.index("COVERAGE_MODE = 'strict'") < masking.index('mask_coverage.tables(')
    assert 'surrogate_outcomes.build' not in masking
    assert 'surrogate_outcomes.build' in shape
    assert 'rewriter_paths =' in shape
    assert 'mask_coverage.included_system' not in shape


def test_span_precision_runs_ignore_and_false_positives():
    record = doc('John Smith met Alice', spans=[(0, 10, 'PERSON_NAME')])
    counts = score(record, [(0, 4), (5, 10), (15, 20)])
    assert counts['span_tp'] == 1 and counts['span_fp'] == 1
    assert m.rates(counts)['span_precision'] == .5
    assert counts == score(record, [(0, 10), (15, 20)])
    record['ignore_spans'] = [dict(start=15, end=20)]
    assert score(record, [(0, 10), (15, 20)])['span_fp'] == 0
    partial = score(doc(), [(5, 10)])
    assert m.rates(partial)['span_precision'] == 1
    assert m.rates(partial)['span_strict_recall'] == 0
    assert m.rates(partial)['span_relaxed_recall'] == 1


def test_span_precision_never_bridges_gold_into_clean_text():
    # Selecting the whole sentence used to be one run touching gold: precision 1. The clean tail is a false
    # positive now, and it is one whether the selection arrives as one interval or as two.
    record = doc('John Smith met Alice', spans=[(0, 10, 'PERSON_NAME')])
    whole = score(record, [(0, 20)])
    assert (whole['span_tp'], whole['span_fp']) == (1, 1)
    assert m.rates(whole)['span_precision'] == .5 and m.rates(whole)['span_strict_recall'] == 1
    assert whole['span_tp'] == score(record, [(0, 10), (11, 20)])['span_tp']
    # Two gold spans hit through one run are two hits, the clean word between them one false positive.
    two = doc('John Smith met Alice Brown', spans=[(0, 10, 'PERSON_NAME'), (15, 26, 'PERSON_NAME')])
    counts = score(two, [(0, 26)])
    assert (counts['span_tp'], counts['span_fp']) == (2, 1)
    assert score(two, [(0, 10), (15, 26)])['span_fp'] == 0
    # Punctuation and whitespace around gold are never false positives; a spilled clean token is.
    prefixed = doc('Dr. John Smith, MD', spans=[(4, 14, 'PERSON_NAME')])
    assert score(prefixed, [(3, 15)])['span_fp'] == 0
    assert score(prefixed, [(0, 15)])['span_fp'] == 1
    assert score(prefixed, [(0, 18)])['span_fp'] == 2
    # Ignored regions stay out of both sides.
    prefixed['ignore_spans'] = [dict(start=16, end=18)]
    assert score(prefixed, [(0, 18)])['span_fp'] == 1
    # A false-positive run is counted once however many clean tokens it covers.
    assert score(doc('John Smith met Alice Brown', [(0, 10, 'PERSON_NAME')]), [(0, 26)])['span_fp'] == 1


def test_micro_average_column_pools_complete_gold_benchmarks():
    import pandas as pd
    partial, full = [score(doc(), [(0, 4)])], [score(doc(), [(0, 4), (5, 10)])]
    frame = pd.DataFrame([_run('a', 'x', partial), _run('b', 'x', full), _run('a', 'y', partial),
                          _run('privasis_zero_hard', 'x', partial), _run('privasis_zero_hard', 'y', partial)])
    table = m.tables(frame, ['x', 'y'])['token']
    assert m.POOLED_HEAD == 'Micro avg'
    assert rf'\multicolumn{{3}}{{c}}{{\textbf{{{m.POOLED_HEAD}}}}}' in table
    rows = {line.split(' & ')[0]: line.split(' & ') for line in table.splitlines() if line[:3] in ('x &', 'y &')}
    # 3 of 4 gold tokens over a and b, precision 1; the incomplete-gold Privasis run is left out.
    assert rows['x'][-2:] == [r'\textbf{0.750}', r'\textbf{0.857} \\']
    assert rows['y'][-2:] == ['--', r'-- \\']  # benchmark b missing: no comparable total
    assert 'gray' in table and 'gray' not in ' & '.join(rows['x'][-2:])  # the pooled column is never greyed
    pooled = m.cross_benchmark(frame[frame.scrubber.eq('x')], ['x'], benchmarks=['a', 'b']).set_index('averaging')
    assert round(pooled.at['micro', 'token_recall'], 3) == .75


def _shared_runs(tmp_path, benchmark='nemotron_test'):
    """Two systems on three inputs: `radar` verifies all three, `radar_lora64` only the first two."""
    folder = tmp_path / benchmark
    folder.mkdir()
    texts = ['John Smith', 'Jane Doe', 'Sam Roe']
    gated = [doc(text, [(0, len(text), 'PERSON_NAME')], radar_copy_probabilities=[[0, 4, .1]], sample_id=i)
             for i, text in enumerate(texts)]
    gated[2]['radar_copy_probabilities'] = [[0, 7, .1]]  # fully covered, so scoring it moves radar's recall
    ungated = [dict(d) for d in gated]
    del ungated[2]['radar_copy_probabilities']
    results = []
    for system, records in [('radar', gated), ('radar_lora64', ungated)]:
        path = folder / f'documents.{system}.jsonl'
        path.write_text(''.join(json.dumps(d) + '\n' for d in records))
        results.append(s.evaluate_file(path, cache_dir=tmp_path / 'cache', scoring_policy='mask_coverage'))
    return results


def test_shared_population_scores_every_system_on_the_same_documents(tmp_path):
    results = _shared_runs(tmp_path)
    population = r.verified_population(results, ['radar', 'radar_lora64'])
    assert set(population) == {'nemotron_test'} and len(population['nemotron_test']) == 2
    assert {key[0] for key in population['nemotron_test']} == {'0', '1'}
    own, own_coverage = r.full_population(results, scope_policy='per_scrubber')
    shared, coverage = r.full_population(results, scope_policy='per_scrubber', population=population)
    # Own evidence: radar scores 3 documents, its twin 2. Shared: both score the same 2 (gold token 4 = 2 + 2).
    assert own.set_index('scrubber').gold_token.to_dict() == {'radar': 6, 'radar_lora64': 4}
    assert shared.gold_token.tolist() == [4, 4] and shared.population.eq('shared').all()
    assert own.population.eq('own').all()
    assert shared.documents.tolist() == [3, 3]  # every input still counts as an input
    assert shared.token_strict_recall_micro.tolist() == [.5, .5]
    assert own.set_index('scrubber').token_strict_recall_micro.round(3).to_dict() == {'radar': .667, 'radar_lora64': .5}
    by = coverage.set_index('scrubber')
    assert by.population_documents.tolist() == [2, 2]
    assert by.loc['radar', 'unshared_verified_documents'] == 1 and by.loc['radar_lora64', 'unshared_verified_documents'] == 0
    assert by.loc['radar', 'unshared_verified_gold_token'] == 2
    assert by.gold_token.tolist() == [6, 6]  # the total over all inputs stays a coverage figure
    assert 'population_documents' not in own_coverage
    # The sweep pools the same population, so its slice reproduces the tables.
    from src.detection_bench.benchmarks import mask_coverage_sweep as sweep
    frame = sweep.sweep_frame({.7: results}, 'radar', population=population)
    sweep.check_against(frame, shared, copy_threshold=.7)
    with pytest.raises(ValueError):
        sweep.check_against(sweep.sweep_frame({.7: results}, 'radar'), shared, copy_threshold=.7)


def test_shared_population_rejects_unverified_or_foreign_documents(tmp_path):
    results = _shared_runs(tmp_path)
    all_three = {'nemotron_test': frozenset(k for k in r.verified_population(results[:1])['nemotron_test'])}
    assert len(all_three['nemotron_test']) == 3
    with pytest.raises(ValueError, match='unverified'):
        r.full_population(results, scope_policy='per_scrubber', population=all_three)
    with pytest.raises(ValueError, match='No shared population'):
        r.full_population(results, scope_policy='per_scrubber', population={'other': frozenset()})
    with pytest.raises(ValueError, match='not a subset'):
        r.full_population(results, scope_policy='per_scrubber',
                          population={'nemotron_test': frozenset({('9', 'x', 0)})})
    with pytest.raises(ValueError, match='Every system needs a run'):
        r.verified_population(results, ['radar', 'radar_lora64', 'piiranha'])


def test_pooled_rates_leave_unavailable_documents_out(tmp_path):
    # Per benchmark: one verified document with half its gold tokens covered, and one without a gate.
    results = []
    for benchmark in ['nemotron_test', 'redact_full']:
        folder = tmp_path / benchmark
        folder.mkdir()
        path = folder / 'documents.radar.jsonl'
        path.write_text(''.join(json.dumps(d) + '\n' for d in [doc(radar_copy_probabilities=[[0, 4, .1]]), doc()]))
        results.append(s.evaluate_file(path, cache_dir=tmp_path / 'cache', scoring_policy='mask_coverage'))
    frame, coverage = r.full_population(results, scope_policy='per_scrubber')
    # A score row counts the verified document's gold, as its rates do; the total stays in the coverage frame.
    assert frame.gold_token.tolist() == [2, 2] and coverage.gold_token.tolist() == [4, 4]
    assert frame.token_strict_recall_micro.tolist() == [.5, .5]
    row = next(line for line in m.tables(frame, ['radar'])['token'].splitlines() if line.startswith('radar & '))
    assert row.split(' & ')[-2] == r'\textbf{0.500}'  # pooled recall 2 / 4, not 2 / 8
    pooled = m.cross_benchmark(frame, ['radar']).set_index('averaging')
    assert pooled.at['micro', 'token_recall'] == .5 and pooled.at['micro', 'gold_token'] == 4


def test_span_f1_table():
    import pandas as pd
    counts = score(doc('John Smith met Alice', spans=[(0, 10, 'PERSON_NAME')]), [(5, 10), (15, 20)])
    frame = pd.DataFrame([dict(benchmark='test', scrubber='radar', scoring_policy=m.POLICY,
                               **m.aggregate([counts]))])
    strict = m.tables(frame, ['radar'])['span']
    overlap = m.tables(frame, ['radar'], mode='overlap')['span']
    assert 'Span-level masking coverage' in strict
    assert '0.667' in overlap.split(r'\midrule')[1]  # span precision=1/2, overlap recall=1
    assert '0.000' in strict.split(r'\midrule')[1]  # strict recall=0


def _run(benchmark, scrubber, documents):
    return dict(benchmark=benchmark, scrubber=scrubber, scoring_policy=m.POLICY, documents=len(documents),
                **m.aggregate(documents))


def test_document_macro_f1_is_mean_of_document_f1():
    # Document one: precision 1, strict recall 0 (F1 0); document two: everything selected (F1 1).
    result = m.aggregate([score(doc(), [(0, 2)]), score(doc(), [(0, 10)])])
    assert result['token_strict_f1_macro'] == .5
    assert result['token_relaxed_f1_macro'] == (2 * .5 / 1.5 + 1) / 2
    assert result['span_strict_f1_macro'] == .5


def test_cross_benchmark_averagings():
    import pandas as pd
    # Benchmark a: one document, half the gold tokens selected, no false positives.
    # Benchmark b: two documents, every gold token selected plus one false positive each.
    a = [score(doc(), [(0, 4)])]
    b = [score(doc('John Smith met Alice', spans=[(0, 10, 'PERSON_NAME')]), [(0, 10), (15, 20)])] * 2
    frame = pd.DataFrame([_run('a', 'x', a), _run('b', 'x', b)])
    summary = m.cross_benchmark(frame, ['x'])
    assert list(summary.averaging) == list(m.AVERAGINGS)
    by = summary.set_index('averaging')
    assert by.at['micro', 'documents'] == 3 and by.at['micro', 'gold_token'] == 6
    # Pooled: 5 hits / 5 selected gold tokens + 2 false positives; 5 of 6 gold tokens fully covered.
    assert by.at['micro', 'token_precision'] == pytest.approx(5 / 7)
    assert by.at['micro', 'token_recall'] == pytest.approx(5 / 6)
    assert by.at['micro', 'token_f1'] == pytest.approx(2 * (5 / 7) * (5 / 6) / (5 / 7 + 5 / 6))
    # Each benchmark counts once: precision (1 + 2/3) / 2, recall (1/2 + 1) / 2.
    assert by.at['macro_benchmark', 'token_precision'] == pytest.approx((1 + 2 / 3) / 2)
    assert by.at['macro_benchmark', 'token_recall'] == pytest.approx(.75)
    assert by.at['macro_benchmark', 'token_f1'] == pytest.approx((2 / 3 + .8) / 2)
    # Each document counts once: (1 + 2/3 + 2/3) / 3 and (1/2 + 1 + 1) / 3.
    assert by.at['macro_document', 'token_precision'] == pytest.approx((1 + 4 / 3) / 3)
    assert by.at['macro_document', 'token_recall'] == pytest.approx(2.5 / 3)
    assert by.at['macro_document', 'span_recall'] == pytest.approx(2 / 3)
    # Overlap mode: the untouched `Smith` token stays a miss, but its span is overlapped.
    overlap = m.cross_benchmark(frame, ['x'], mode='overlap').set_index('averaging')
    assert overlap.at['micro', 'token_recall'] == pytest.approx(5 / 6)
    assert overlap.at['micro', 'span_recall'] == 1 and overlap.at['macro_document', 'span_recall'] == 1
    restricted = m.cross_benchmark(frame, ['x'], benchmarks=['b'])
    assert restricted.benchmarks.iloc[0] == 1 and restricted.set_index('averaging').at['micro', 'token_recall'] == 1


def test_cross_benchmark_requires_complete_grid_and_tables():
    import pandas as pd
    a = [score(doc(), [(0, 4)])]
    frame = pd.DataFrame([_run('a', 'x', a), _run('b', 'x', a), _run('a', 'y', a)])
    with pytest.raises(ValueError, match="Incomplete benchmark grid: {'y': \\['b'\\]}"):
        m.cross_benchmark(frame, ['x', 'y'])
    with pytest.raises(ValueError, match='Incomplete benchmark grid'):
        m.cross_benchmark(frame, ['x', 'z'])
    with pytest.raises(ValueError, match='mode'):
        m.cross_benchmark(frame, ['x'], mode='loose')
    with pytest.raises(ValueError, match='Masking tables'):
        m.cross_benchmark(frame.assign(scoring_policy='entity_replacement_v1'), ['x'])
    summary = m.cross_benchmark(frame, ['x', 'y'], benchmarks=['a'])
    tables = m.cross_benchmark_table(summary, ['x', 'y'], label='tab:cross', caption_scope='all benchmarks',
                                     dim_precision=True)
    assert set(tables) == set(m.LEVELS) and r'\label{tab:cross-token}' in tables['token']
    table = tables['token']
    assert 'Macro over benchmarks' in table and 'Macro over documents' in table and 'Micro (pooled counts)' in table
    assert table.count(r'\textbf{F1}') == 3 and 'across 1 benchmarks' in table
    assert '\\textcolor{gray}{\\textbf{0.667}}' in table  # F1 greyed, ties both bold
    assert '\\textcolor{gray}{\\textbf{0.500}}' not in table  # recall is never greyed
    plain = m.cross_benchmark_table(summary, ['x', 'y'], label='tab:cross', caption_scope='complete-gold')['token']
    assert 'gray' not in plain.split('\\midrule')[1]
    with pytest.raises(ValueError, match='mixes'):
        m.cross_benchmark_table(pd.concat([summary, summary.assign(benchmark_names='a,b')]), ['x', 'y'],
                                label='t', caption_scope='s')


def test_all_types_scope_scores_every_gold_label(tmp_path):
    # 'Acme Corp' is ORGANIZATION: outside every claimed scope, so it is ignored under the default
    # scope and counted as gold under the all-types scope (the untouched benchmark).
    import pandas as pd
    folder = tmp_path / 'privasis_zero_hard'
    folder.mkdir()
    path = folder / 'documents.radar.jsonl'
    text = 'John Smith at Acme Corp'
    record = doc(text, spans=[(0, 10, 'PERSON_NAME'), (14, 23, 'ORGANIZATION')], radar_copy_probabilities=[[0, 10, .1]])
    path.write_text(json.dumps(record) + '\n')
    claimed = s.evaluate_file(path, cache_dir=tmp_path / 'cache', scoring_policy='mask_coverage')
    every = s.evaluate_file(path, cache_dir=tmp_path / 'cache', scoring_policy='mask_coverage', supported_types_only=False)
    assert claimed['records_path'] != every['records_path'] and '.all_types.' in str(every['records_path'])
    assert every['header']['kinds'] is None and not every['header']['supported_types_only']
    per_system, _ = r.full_population([claimed], scope_policy='per_scrubber')
    with pytest.raises(ValueError, match='Invalid supported category scope'):
        r.full_population([every], scope_policy='per_scrubber')
    all_types, coverage = r.full_population([every], scope_policy='common')
    assert per_system.gold_token.iloc[0] == 2 and all_types.gold_token.iloc[0] == 4
    assert per_system.token_strict_recall_micro.iloc[0] == 1 and all_types.token_strict_recall_micro.iloc[0] == .5
    assert all_types.scope_policy.iloc[0] == 'common' and all_types.kinds.iloc[0] is None
    assert coverage.gold_token.iloc[0] == 4
    assert m.scope_note(per_system) == m.PER_SYSTEM_SCOPE_NOTE
    assert m.scope_note(all_types) == m.ALL_TYPES_SCOPE_NOTE
    assert m.scope_note(pd.DataFrame([_run('a', 'x', [score(doc(), [(0, 4)])])])) == m.PER_SYSTEM_SCOPE_NOTE
    with pytest.raises(ValueError, match='Mixed category scopes'):
        m.scope_note(pd.concat([per_system, all_types]))
    tables = m.tables(all_types, ['radar'], label='tab:benchmark-masking-all-types')
    assert 'Every gold category counts' in tables['token'] and m.PER_SYSTEM_SCOPE_NOTE not in tables['token']
    assert r'\label{tab:benchmark-masking-all-types-token}' in tables['token']
    default = m.tables(per_system, ['radar'])
    assert 'Category scopes are per system' in default['span'] and r'\label{tab:benchmark-masking-span}' in default['span']
    summary = m.cross_benchmark(all_types, ['radar'])
    assert summary.kind_scope.eq(m.ALL_TYPES_SCOPE_NOTE).all()
    cross = m.cross_benchmark_table(summary, ['radar'], label='tab:cross-all-types', caption_scope='all benchmarks')
    assert 'Every gold category counts' in cross['span'] and m.PER_SYSTEM_SCOPE_NOTE not in cross['span']
    with pytest.raises(ValueError, match='mixes category scopes'):
        m.cross_benchmark_table(pd.concat([summary, summary.assign(kind_scope='other')]), ['radar'],
                                label='t', caption_scope='s')


def test_unified_notebook_defaults_to_supported_pii_taxonomy():
    from src.detection_bench.commands._build_benchmark_eval_nb import build
    # Read only code cells when checking the scope switch.
    def code(notebook):
        return '\n'.join(''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code')
    default, twin = code(build()), code(build(kind_scope='pii'))
    assert "KIND_SCOPE = 'claimed'" in default and "KIND_SCOPE = 'all'" not in default
    assert "KIND_SCOPE = 'pii'" in twin and "KIND_SCOPE = 'claimed'" not in twin
    assert twin.replace("KIND_SCOPE = 'pii'", "KIND_SCOPE = 'claimed'") == default
    assert "KIND_SCOPE = 'all'" in code(build(kind_scope='all'))
    assert "EVAL_KINDS = frozenset(PII_KINDS)" in twin
    assert twin.count("kinds=EVAL_KINDS") == 2
    assert "supported_types_only=KIND_SCOPE == 'claimed'" in default
    assert "scope_policy='per_scrubber' if KIND_SCOPE == 'claimed' else 'common'" in default
    assert "{OUT_TAG}" in default
    with pytest.raises(ValueError):
        build(kind_scope='none')


@pytest.mark.parametrize('system', ['privasis_cleaner', 'privasis_cleaner_4b_replace', 'anonymizer_4b', 'openpipe_radar'])
def test_rewriters_use_standalone_mask_conversion(system):
    from src.detection_bench.benchmarks.edit_masks import mask_record
    record = doc('John Smith works for Acme', [(21, 25, 'ORGANIZATION')])
    record['scrubbed_text'] = 'John Smith works for Other'
    masked, edits = mask_record(record, system)
    evidence = s.reconstruct(record, system, scoring_policy='mask_coverage')
    assert not evidence.verified
    assert evidence.reason
    assert evidence.intervals == tuple(map(tuple, masked['masked_spans']))
    assert evidence.evidence == 'rewriter_masks:' + edits.evidence
    assert m.record_counts(record, 'privasis_zero_hard', None, evidence)['span_full'] == 1
    changed_gold = {**record, 'spans': []}
    assert s.reconstruct(changed_gold, system, scoring_policy='mask_coverage') == evidence


def test_estimates_are_scored_explicitly_and_keep_separate_coverage(tmp_path):
    folder = tmp_path / 'privasis_zero_hard'
    folder.mkdir()
    path = folder / 'documents.privasis_cleaner.jsonl'
    record = doc()
    record['scrubbed_text'] = ''
    path.write_text(json.dumps(record) + '\n')
    result = s.evaluate_file(path, cache_dir=tmp_path / 'cache', scoring_policy='mask_coverage')
    assert result['records'] == {'estimated': 1}
    assert result['failures'] == {'no_operation_evidence': 1}
    assert not r.verified_population([result])['privasis_zero_hard']
    population = r.verified_population([result], include_estimated=True)
    assert len(population['privasis_zero_hard']) == 1
    frame, coverage = r.full_population([result], scope_policy='per_scrubber',
                                       population=population, include_estimated=True)
    assert frame.iloc[0].span_strict_recall_micro == 1
    assert coverage.iloc[0].estimated_documents == 1
    assert coverage.iloc[0].verified_documents == 0
    summary = m.summary_frame([result])
    assert summary.iloc[0].estimated_documents == 1
    assert summary.iloc[0].estimated_gold_token == 2


@pytest.mark.parametrize('system', ['anonymizer_4b', 'privasis_cleaner'])
def test_saved_file_and_direct_evaluation_have_identical_counts(tmp_path, system):
    from src.detection_bench.commands.mask_rewriter_edits import mask_file, masked_output
    folder = tmp_path / 'privasis_zero_hard'
    folder.mkdir()
    path = folder / f'documents.{system}.jsonl'
    record = doc(scrubber=system)
    record['scrubbed_text'] = 'James Smith'
    if system.startswith('anonymizer'):
        record['anonymizer_replacements'] = [{'original': 'John Smith', 'replacement': 'James Smith'}]
    path.write_text(json.dumps(record) + '\n')
    twin = masked_output(path)
    mask_file(path, twin)
    direct, saved = [s.evaluate_file(p, cache_dir=tmp_path / 'cache', scoring_policy='mask_coverage')
                     for p in (path, twin)]
    assert direct['header']['kinds'] == saved['header']['kinds']
    assert direct['counts'] == saved['counts']
    assert direct['records'] == saved['records']
    assert direct['evidence'] == saved['evidence']


@pytest.mark.parametrize('intervals,expected_fp', [([(0, 10)], 0), ([(0, 24)], 1)])
def test_no_scope_gold_protects_gold_and_ignore_regions(intervals, expected_fp):
    record = doc('John Smith clean ignored', [(0, 10, 'PERSON_NAME')],
                 ignore_spans=[dict(start=17, end=24)])
    counts = m.record_counts(record, 'privasis_zero_hard', frozenset({'EMAIL'}),
                             s.Selection(tuple(intervals), 'gate', True))
    result = m.aggregate([counts])
    assert result['gold_char'] == result['gold_token'] == result['gold_span'] == 0
    assert result['token_fp'] == result['span_fp'] == expected_fp
    assert result['scored_documents'] == result['no_gold_documents'] == 1
    assert result['token_precision_macro'] == 0
    assert math.isnan(result['token_strict_recall_macro'])
    assert math.isnan(result['token_strict_f1_macro'])


def test_cross_benchmark_no_gold_macro_denominators():
    import pandas as pd
    positive = score(doc(), [(0, 10)])
    negative = score(doc('Hello', []), [(0, 5)])
    untouched = score(doc('Hello', []), [])
    frame = pd.DataFrame([_run('a', 'x', [positive]), _run('b', 'x', [negative, untouched])])
    summary = m.cross_benchmark(frame, ['x']).set_index('averaging')
    assert summary.at['micro', 'token_precision'] == pytest.approx(2 / 3)
    assert summary.at['micro', 'token_recall'] == 1
    assert summary.at['macro_document', 'token_precision'] == pytest.approx(1 / 3)
    for level in m.LEVELS:
        assert summary.at['macro_document', f'{level}_recall'] == 1
        assert summary.at['macro_document', f'{level}_f1'] == 1
    assert summary.at['macro_document', 'scored_gold_documents'] == 1
    assert summary.at['macro_document', 'no_gold_documents'] == 2
    all_negative = m.cross_benchmark(frame[frame.benchmark.eq('b')], ['x']).set_index('averaging')
    assert math.isnan(all_negative.at['macro_document', 'token_recall'])
    assert math.isnan(all_negative.at['macro_document', 'token_f1'])
    assert math.isnan(m.aggregate([])['token_precision_macro'])


def test_no_gold_population_and_sweep(tmp_path):
    from src.detection_bench.benchmarks import mask_coverage_sweep as sweep
    folder = tmp_path / 'nemotron_test'
    folder.mkdir()
    path = folder / 'documents.radar.jsonl'
    records = [doc(radar_copy_probabilities=[[0, 10, .1]]),
               doc('Hello', [], radar_copy_probabilities=[[0, 5, .1]]),
               doc('Unavailable', [])]
    path.write_text(''.join(json.dumps(record) + '\n' for record in records))
    result = s.evaluate_file(path, cache_dir=tmp_path / 'cache', scoring_policy='mask_coverage')
    population = r.verified_population([result], ['radar'])
    frame, coverage = r.full_population([result], ['radar'], scope_policy='per_scrubber', population=population)
    row = frame.iloc[0]
    assert row.scored_documents == 2 and row.no_gold_documents == 1
    assert coverage.iloc[0].scored_gold_documents == coverage.iloc[0].no_gold_documents == 1
    assert coverage.iloc[0].unavailable_documents == 1
    assert row.token_precision_micro == pytest.approx(2 / 3)
    threshold = result['header']['copy_threshold']
    swept = sweep.sweep_frame({threshold: [result]}, 'radar', scope_policy='per_scrubber', population=population)
    sweep.check_against(swept, frame, copy_threshold=threshold)
    assert swept.no_gold_documents.eq(1).all()
