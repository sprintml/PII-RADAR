import gzip
import json
import math

import pandas as pd
import pytest

from src.detection_bench.benchmarks import selection as s, replacement as r
from src.detection_bench.benchmarks.registry import SINGLE_PERSON_BENCHMARKS


def radar(text, output, spans, **kw):
    return s.reconstruct(dict(text=text, scrubbed_text=output,
        radar_copy_probabilities=[[a, b, .1] for a, b in spans], **kw), 'radar', mode='replacement')


@pytest.mark.parametrize('original,replacement', [('antoni@gmail.com', 'bartek@gmail.com'),
    ('Mary Jones', 'Mark Jones'), ('😀é', '😀ü'), ('Mary', ''), ('Mary', 'Mary'), ('Mary', ' Mary ')])
def test_changed_operations(original, replacement):
    text, output = f'Hi {original}!', f'Hi {replacement}!'
    span = (3, 3 + len(original))
    found = radar(text, output, [span])
    assert found.verified
    assert found.intervals == ((span,) if r.changed(original, replacement) else ())
    assert found.operations[0][:2] == span


def test_mask_surrogate_equivalence():
    a = s.reconstruct(dict(text='Hi Mary Jones!', scrubbed_text='Hi [MASKED_PERSON]!'), 'pplx', mode='replacement')
    b = radar('Hi Mary Jones!', 'Hi Mark Jones!', [(3, 13)])
    assert a.intervals == b.intervals == ((3, 13),)


def test_mismatch_recovery_and_invalid_evidence():
    a = radar('Hi Mary!', 'Hi Mark!', [(3, 7)], radar_replacements=[dict(original='Mary', replacement='Wrong')])
    assert a.verified and a.ledger_replay == 'ledger_replay_mismatch'
    b = radar('Hi Mary!', 'Bye Mark!', [(3, 7)])
    assert not b.verified
    c = radar('Hi Mary!', 'Hi Mary!', [(3, 7)])
    assert c.verified and not c.intervals and c.unchanged_operations == 1
    d = radar('Hi Mary!', 'Hi Mark!', [(3, 99)])
    assert not d.verified and d.reason == 'invalid_radar_gate'


def test_alignment_ambiguity_and_budget(monkeypatch):
    # The middle copied x can align twice, changing whether either operation is unchanged.
    a = radar('A x B', 'A x B x B', [(0, 1), (4, 5)])
    assert not a.verified and a.reason == 'ambiguous_alignment'
    monkeypatch.setattr(s, 'MAX_ALIGNMENT_STATES', 1)
    assert radar('Mary', 'Mark', [(0, 4)]).reason == 'alignment_budget'


def test_whitespace_and_unicode_not_normalized():
    assert radar('Hi Mary there', 'HiMarkthere', [(3, 7)]).verified
    assert not radar('é Mary!', 'é Mark!', [(2, 6)]).verified
    assert r.canonicalize([(0, 2), (2, 4), (1, 3), (5, 6)]) == ((0, 4), (5, 6))


def test_insertion_is_diagnostic():
    a = s.reconstruct(dict(text='Hi', scrubbed_text='Hi Mary', openpipe_replacements=[]), 'openpipe', mode='replacement')
    assert not a.verified and not a.intervals and a.inserted_tokens


def test_macro_and_micro_hand_counts():
    docs = [s.score_intervals('A B C', [(0, 1)], [(0, 1)]),
            s.score_intervals('A B C', [(0, 5)], []), s.score_intervals('none', [], [])]
    out = r.aggregate(docs)
    assert out['char_f1_micro'] == pytest.approx(2 / 7)
    assert out['token_f1_micro'] == pytest.approx(2 / 5)
    assert out['span_f1_micro'] == pytest.approx(2 / 3)
    for level in s.LEVELS:
        assert out[f'{level}_f1_macro'] == .5
        assert out[f'{level}_macro_documents'] == 2
    assert math.isnan(r.aggregate([])['char_f1_macro'])
    assert math.isnan(r.aggregate([])['char_f1_micro'])


def run(tmp_path, system, keys, kinds=None):
    counts = s.score_intervals('Mary', [(0, 4)], [(0, 4)])
    path = tmp_path / f'{system}.gz'
    with gzip.open(path, 'wt') as f:
        for sample, occurrence, verified in keys:
            f.write(json.dumps(dict(id=sample, fingerprint='hash', occurrence=occurrence,
                                    track='verified' if verified else 'estimated', counts=counts)) + '\n')
    return dict(benchmark='toy', scrubber=system, records_path=str(path),
        header=dict(mode='replacement', limit=None, kinds=kinds), records={'verified': len(keys)},
        counts={'verified': counts, 'estimated': {}})


def test_shared_duplicates_scopes_missing_empty(tmp_path):
    a = run(tmp_path, 'a', [('one', 0, True), ('one', 1, True)], ['PERSON_NAME'])
    b = run(tmp_path, 'b', [('one', 0, True), ('one', 1, False)], ['EMAIL'])
    scores, diagnostics = r.shared_population([a, b], ['a', 'b', 'missing'])
    assert list(scores.shared_documents) == [1, 1]
    assert diagnostics.iloc[-1].status == 'missing'
    b = run(tmp_path, 'b', [('two', 0, True)])
    scores, _ = r.shared_population([a, b])
    assert scores.char_f1_micro.isna().all()
    a['header']['limit'] = 1
    with pytest.raises(ValueError):
        r.shared_population([a])


def test_level_tables_ties_grey_missing():
    benchmark = sorted(SINGLE_PERSON_BENCHMARKS)[0]
    rows = [dict(benchmark=benchmark, scrubber=system,
                 **{f'{level}_{metric}_{avg}': value for level in s.LEVELS
                    for metric in r.LEVEL_METRICS for avg in ('micro', 'macro')})
            for system, value in [('a', .90001), ('b', .90002), ('c', .8)]]
    tables = r.level_tables(pd.DataFrame(rows), ['a', 'b', 'c', 'missing'])
    assert sorted(tables) == sorted((level, avg) for level in s.LEVELS for avg in ('micro', 'macro'))
    for (level, averaging), table in tables.items():
        assert table.count(r'\begin{table}') == 1
        assert rf'\label{{tab:benchmark-replacements-{level}-{averaging}}}' in table
        # Precision, recall and F1, one row each: two systems tie at the top, one trails, one is missing.
        assert table.count(r'\textbf{0.900}') == 6
        assert table.count(r'\underline{0.800}') == 3
        # Only precision and F1 are dimmed on an incomplete-gold benchmark.
        assert table.count(r'\textcolor{gray}{\textbf{0.900}}') == 4
        assert table.count('--') == 3


def test_unchanged_ledger_ambiguity_and_confirmed_insertions():
    a = s.reconstruct(dict(text='Mary Mary', scrubbed_text='Mary Mary',
        openpipe_replacements=[dict(original='Mary', replacement='Mary')]), 'openpipe', mode='replacement')
    assert a.verified and not a.intervals
    b = s.reconstruct(dict(text='Hi', scrubbed_text='Hi Mary',
        openpipe_replacements=[dict(original='', replacement=' Mary')]), 'openpipe', mode='replacement')
    assert b.verified and not b.intervals and b.inserted_tokens == 1
    assert b.operations == ((2, 2, ' Mary'),)
    assert b.unchanged_operations == 0


def test_internal_whitespace_only_change():
    result = radar('Mary Jones', 'Mary  Jones', [(0, 10)])
    assert result.verified and not result.intervals


def test_partial_exact_and_canonical_gold():
    record = dict(text='Mary', spans=[dict(start=0, end=2, label='PERSON_NAME', value='Ma'),
                                   dict(start=2, end=4, label='PERSON_NAME', value='ry')])
    counts = s.record_counts(record, 'toy', None, s.Selection(((0, 4),), 'test', True), mode='replacement')
    assert counts['span_tp'] == 1
    counts = s.score_intervals('Mary', [(0, 4)], [(0, 2)])
    assert counts['char_tp'] == 2 and counts['span_tp'] == 0


def test_mask_budget_reported(monkeypatch):
    monkeypatch.setattr(s, 'MAX_ALIGNMENT_STATES', 0)
    result = s.reconstruct(dict(text='Mary', scrubbed_text='[MASKED_PERSON]'), 'pplx', mode='replacement')
    assert not result.verified and result.reason == 'alignment_budget'


def test_replacement_cache_is_separate_and_incomplete_gold_numeric(tmp_path):
    benchmark = sorted(SINGLE_PERSON_BENCHMARKS)[0]
    source = tmp_path / benchmark / 'documents.pplx.jsonl'
    source.parent.mkdir()
    source.write_text(json.dumps(dict(sample_id='one', text='Mary', scrubbed_text='[MASKED_PERSON]',
        spans=[dict(start=0, end=4, label='PERSON_NAME', value='Mary')])) + '\n')
    selection = s.evaluate_file(source, cache_dir=tmp_path / 'cache')
    replacement = s.evaluate_file(source, cache_dir=tmp_path / 'cache', mode='replacement')
    assert selection['records_path'] != replacement['records_path']
    assert 'replacement_v3' in replacement['records_path']
    assert s.evaluate_file(source, cache_dir=tmp_path / 'cache', mode='replacement') == replacement
    frame = s.summary_frame([replacement])
    assert frame.loc[frame.track.eq('verified'), 'char_f1'].iloc[0] == 1


def test_notebook_exports_per_level_tables():
    from src.detection_bench.commands._build_benchmark_eval_nb import build
    # The builder generates the executed paper notebook (`benchmark_eval.ipynb`), so these pin that notebook's text.
    source = '\n'.join(''.join(c['source']) for c in build()['cells'])
    # Masking tables preserve averaging/scope policies. The per-level tables are named in the prose; the only
    # per-level export the code writes is the copy-threshold sweep table, and the kinds cell writes its own table.
    assert source.count('.tex') == 9
    # No cross-benchmark export, and the tables cell only prints: the per-benchmark and combined files are gone.
    assert 'benchmark_masking_cross_{scope}_{level}{OUT_TAG}.tex' not in source
    assert 'benchmark_masking_{level}{OUT_TAG}.tex' not in source
    assert 'benchmark_masking_tables{OUT_TAG}.tex' not in source
    # The sweep export carries the category-scope tag (empty by default, `_all_types` under `KIND_SCOPE = 'all'`)
    # and its stem is `benchmark_masking_copy_threshold` for the reference system, `pii_radar`.
    assert "f'{stem}_{level}{OUT_TAG}.tex'" in source
    assert "SWEEP_REFERENCE = 'pii_radar'" in source
    assert "'benchmark_masking_copy_threshold' + ('' if s == SWEEP_REFERENCE else f'_{s}')" in source
    assert 'stem = sweep_stems[RADAR]' in source
    assert 'mask_coverage.tables(shared, SCRUBBERS, mode=COVERAGE_MODE,' in source
    assert 'scoring_policy="mask_coverage"' in source
    assert "BENCHMARK_EVAL_WORKERS', '4'" in source
    # The executed notebook fixes its own gate; it is not `s.MASK_COVERAGE_COPY_THRESHOLD`.
    assert 'RADAR_COPY_THRESHOLD = 0.95' in source
    assert 'mode="selection"' in source
    assert 'COMMON_CATEGORIES' not in source
    assert "scope_policy='per_scrubber'" in source
    assert "supported_types_only=KIND_SCOPE == 'claimed'" in source


def test_replacement_reconstruction_never_reads_gold():
    record = dict(text='Hi Mary!', scrubbed_text='Hi Mark!', radar_copy_probabilities=[[3, 7, .1]])
    expected = s.reconstruct(record, 'radar', mode='replacement')
    record.update(spans='invalid gold', ignore_spans='invalid ignored regions', kinds=object())
    assert s.reconstruct(record, 'radar', mode='replacement') == expected


def test_macro_predicted_only_document():
    result = r.aggregate([s.score_intervals('Mary', [], [(0, 4)])])
    for level in s.LEVELS:
        for metric in r.LEVEL_METRICS:
            for averaging in ('micro', 'macro'):
                assert math.isnan(result[f'{level}_{metric}_{averaging}'])
        assert result[f'{level}_macro_documents'] == 0
    assert result['scored_documents'] == 0
    assert result['excluded_no_gold_documents'] == 1


@pytest.mark.parametrize('prefix,suffix', [('Regex [a]+ ', ' (x.y)$'), ('\t😀\n ', '\t\n é'), ('', '')])
def test_literal_copied_context(prefix, suffix):
    text = prefix + 'Mary' + suffix
    result = radar(text, prefix + 'Mark' + suffix, [(len(prefix), len(prefix) + 4)])
    assert result.verified and result.intervals == ((len(prefix), len(prefix) + 4),)


def test_concurrent_cache_writers(tmp_path):
    from concurrent.futures import ProcessPoolExecutor
    source = tmp_path / 'toy' / 'documents.pplx.jsonl'
    source.parent.mkdir()
    row = dict(text='Hi Mary!', scrubbed_text='Hi [MASKED_PERSON]!', spans=[])
    source.write_text((json.dumps(row) + '\n') * 500)
    cache = tmp_path / 'cache'
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(s.evaluate_file, source, cache_dir=cache, mode='replacement', force=True)
                for _ in range(2)]
        results = [job.result() for job in jobs]
    assert results[0] == results[1]
    with gzip.open(results[0]['records_path'], 'rt') as stream:
        assert sum(1 for _ in stream) == 500
    assert not list(cache.rglob('*.partial'))


def test_full_population_does_not_require_verified_outputs(tmp_path):
    a = run(tmp_path, 'a', [('one', 0, True), ('one', 1, True)], ['PERSON_NAME'])
    b = run(tmp_path, 'b', [('one', 0, False), ('one', 1, False)], ['PERSON_NAME'])
    scores, coverage = r.full_population([a, b], ['a', 'b', 'missing'])
    assert scores.documents.tolist() == [2, 2]
    assert scores.char_f1_micro.tolist() == [1, 1]
    assert coverage.iloc[1].estimated_gold_char_share == 1
    assert coverage.iloc[-1].status == 'missing'


@pytest.mark.parametrize('problem', ['id', 'fingerprint', 'occurrence', 'duplicate', 'unavailable', 'scope', 'sample', 'gold'])
def test_full_population_rejects_invalid_runs(tmp_path, problem):
    a = run(tmp_path, 'a', [('one', 0, True)])
    b = run(tmp_path, 'b', [('one', 0, False)])
    with gzip.open(b['records_path'], 'rt') as stream:
        doc = json.loads(stream.readline())
    if problem in ('id', 'fingerprint', 'occurrence'):
        doc[problem] = 'different'
    elif problem == 'unavailable':
        b['records']['unavailable'] = 1
    elif problem == 'scope':
        b['header']['kinds'] = ['EMAIL']
    elif problem == 'sample':
        b['header']['limit'] = 1
    elif problem == 'gold':
        doc['counts']['char_fn'] += 1
    with gzip.open(b['records_path'], 'wt') as stream:
        stream.write(json.dumps(doc) + '\n')
        if problem == 'duplicate':
            stream.write(json.dumps(doc) + '\n')
    with pytest.raises(ValueError):
        r.full_population([a, b])


def test_fallback_is_explicit_diff_with_ledger_diagnostics(monkeypatch):
    record = dict(text='Hi Mary!', scrubbed_text='Bye Mark!', radar_copy_probabilities=[[3, 7, .1]],
                  radar_replacements=[dict(original='Mary', replacement='Wrong')])
    result = s.reconstruct(record, 'radar', mode='replacement')
    diff = s.estimate_edits(record['text'], record['scrubbed_text'], None, '')
    assert result.intervals == r.canonicalize(diff.intervals)
    assert result.intervals and result.evidence == 'token_diff' and not result.verified
    assert result.reason == 'output_alignment_mismatch'
    assert result.ledger_replay == 'ledger_replay_mismatch'
    monkeypatch.setattr(s, 'MAX_ALIGNMENT_STATES', 0)
    result = s.reconstruct(record, 'radar', mode='replacement')
    assert result.evidence == 'token_diff' and result.intervals


def test_explicit_scope_uniform_ignored_and_cache_identity(tmp_path):
    source = tmp_path / 'toy' / 'documents.pplx.jsonl'
    source.parent.mkdir()
    row = dict(sample_id='one', text='Mary email', scrubbed_text='[MASKED_PERSON] [MASKED_EMAIL]',
               spans=[dict(start=0, end=4, label='PERSON_NAME', value='Mary'),
                      dict(start=5, end=10, label='EMAIL', value='email')])
    source.write_text(json.dumps(row) + '\n' + json.dumps(dict(row, sample_id='two', spans=row['spans'][1:])) + '\n')
    kw = dict(cache_dir=tmp_path / 'cache', mode='replacement', kinds=frozenset({'PERSON_NAME'}), scope_systems=['pplx'])
    result = s.evaluate_file(source, **kw)
    assert s.evaluate_file(source, **kw) == result
    scores, _ = r.full_population([result])
    uniform, _ = r.full_population([result], counts_key='uniform_counts')
    assert scores.documents.iloc[0] == uniform.documents.iloc[0] == 2
    with gzip.open(result['records_path'], 'rt') as stream:
        docs = [json.loads(line) for line in stream]
    assert docs[0]['counts']['char_fp'] == 0
    assert docs[1]['counts']['char_fn'] == 0
    assert docs[0]['uniform_counts'] is not None
    for update in (dict(kinds=frozenset({'EMAIL'})), dict(scope_systems=['pplx', 'radar']), dict(copy_threshold=.9)):
        # Threshold affects only gate systems; scope changes must always isolate caches.
        other = s.evaluate_file(source, **(kw | update))
        if 'copy_threshold' not in update:
            assert other['records_path'] != result['records_path']
    summary_path = next((tmp_path / 'cache').rglob('*.json'))
    cached = json.loads(summary_path.read_text())
    cached['header']['version'] = -1
    summary_path.write_text(json.dumps(cached))
    assert s.evaluate_file(source, **kw)['header']['version'] == s.SELECTION_VERSION


def test_sensitivity_display_ties_and_undefined():
    def frame(values):
        return pd.DataFrame([dict(benchmark='toy', scrubber=system,
            **{f'{m}_{avg}': value for m in r.METRICS for avg in ('micro', 'macro')})
            for system, value in zip('abcd', values)])
    main = frame([.90001, .90002, .8, math.nan])
    uniform = frame([.8, .9, .9, math.nan])
    result = r.sensitivity_frame(main, uniform)
    subset = result.query("metric == 'char_f1' and averaging == 'micro'").set_index('scrubber')
    assert subset.loc['a', 'rank_change'] == 1
    assert subset.loc['b', 'rank_change'] == 0
    assert subset.loc['c', 'rank_change'] == -1
    assert subset.loc['a', 'difference'] == pytest.approx(.8 - .90001)
    assert math.isnan(subset.loc['d', 'main_rank'])
    assert not subset.loc['d', 'ranking_changed']


@pytest.mark.parametrize('spans,kinds', [
    ([], {'PERSON_NAME'}),
    ([dict(start=0, end=4, label='PERSON_NAME', value='Mary')], {'EMAIL'}),
    ([dict(start=5, end=8, label='ADDRESS', value='132')], {'ADDRESS'}),
])
def test_empty_scoped_gold_excluded_regardless_of_predictions(spans, kinds):
    record = dict(text='Mary 132', spans=spans)
    positive = s.score_intervals('Mary', [(0, 4)], [(0, 4)])
    for predicted in ((), ((0, 8),)):
        counts = s.record_counts(record, 'privasis_zero_hard', frozenset(kinds),
                                 s.Selection(predicted, 'test', True), mode='replacement')
        assert counts['gold_spans'] == 0
        result = r.aggregate([positive, counts])
        assert result['scored_documents'] == result['excluded_no_gold_documents'] == 1
        for level in s.LEVELS:
            for metric in r.LEVEL_METRICS:
                for average in ('micro', 'macro'):
                    assert result[f'{level}_{metric}_{average}'] == 1


def test_privasis_never_infers_unannotated_repeat():
    record = dict(text='Mary met Mary', spans=[dict(start=0, end=4, label='PERSON_NAME', value='Mary')])
    counts = s.record_counts(record, 'privasis_zero_hard', frozenset({'PERSON_NAME'}),
                            s.Selection(((9, 13),), 'test', True), mode='replacement')
    assert counts['gold_spans'] == counts['span_fn'] == counts['span_fp'] == 1
    assert counts['char_fn'] == 4
    assert counts['char_tp'] == 0


def test_per_scrubber_scope_different_denominators_and_population_validation(tmp_path):
    from src.detection_bench.benchmarks.kind_scope import claimed_scope
    from src.detection_bench.benchmarks.labels import PII_KINDS
    runs = [run(tmp_path, system, [('one', 0, True)], sorted(claimed_scope(system, PII_KINDS)))
            for system in ('pplx', 'radar_lora64')]
    for item in runs:
        item['header']['supported_types_only'] = True
    with gzip.open(runs[1]['records_path'], 'rt') as stream:
        doc = json.loads(stream.readline())
    doc['counts'] = s.score_intervals('Mary', [], [(0, 4)])
    def write():
        with gzip.open(runs[1]['records_path'], 'wt') as stream:
            stream.write(json.dumps(doc) + '\n')
    write()
    scores, coverage = r.full_population(runs, scope_policy='per_scrubber')
    assert scores.gold_char.tolist() == [4, 0]
    assert scores.scored_documents.tolist() == [1, 0]
    assert coverage.excluded_no_gold_documents.tolist() == [0, 1]
    assert scores.documents.tolist() == [1, 1]
    assert math.isnan(scores.char_recall_micro.iloc[1])
    with pytest.raises(ValueError):
        r.full_population(runs)  # Common scope still requires equal scopes.
    doc['fingerprint'] = 'different supplied annotation'
    write()
    with pytest.raises(ValueError, match='Mismatched input populations'):
        r.full_population(runs, scope_policy='per_scrubber')
    runs[1]['header']['kinds'] = ['PERSON_NAME']
    with pytest.raises(ValueError, match='Invalid supported category scope'):
        r.full_population(runs, scope_policy='per_scrubber')
