import json

import pandas as pd
import pytest

from src.detection_bench.benchmarks import mask_coverage as m
from src.detection_bench.benchmarks import precision_diagnosis as d
from src.detection_bench.benchmarks import selection as s
from src.detection_bench.benchmarks.generic_tokens import GENERIC_WORDS_ENV, IGNORE_GENERIC_WORDS
from src.detection_bench.benchmarks.kind_scope import claimed_scope
from src.detection_bench.benchmarks.labels import PII_KINDS

BENCHMARK = 'nemotron_test'
SYSTEM = 'pii_radar'


def doc(text, spans=(), ignore=(), **extra):
    return dict(text=text, scrubbed_text=text, language='en',
                spans=[dict(start=a, end=b, label=label, value=text[a:b]) for a, b, label in spans],
                ignore_spans=[dict(start=a, end=b) for a, b in ignore], **extra)


def diagnose(record, intervals, kinds=None, benchmark=BENCHMARK):
    gold = d.document_gold(record, benchmark, kinds)
    lay = d.document_layout(gold)
    return gold, lay, d.score_document(lay, intervals)


def rows(record, intervals, kinds=None):
    gold, lay, score = diagnose(record, intervals, kinds)
    found = d.run_rows(gold, lay, d.document_facts(gold, lay), score, [0.0] * len(gold.text), 0.95)
    return [row for row in found if row['counted']]


CASES = [
    ('John Smith', [(0, 10, 'PERSON_NAME')], (), [(0, 4)]),
    ('John Smith met Mary', [(0, 10, 'PERSON_NAME')], (), [(0, 19)]),
    ('José, Smith! clean ignored', [(0, 12, 'PERSON_NAME')], [(20, 27)], [(0, 4), (7, 12), (14, 19), (20, 27)]),
    ('no gold here at all', [], (), [(3, 7), (13, 15)]),
    ('ab12cd34 John', [(9, 13, 'PERSON_NAME')], (), [(0, 2), (4, 6), (9, 13)]),
    ('Dr. John Smith, MD', [(4, 14, 'PERSON_NAME')], (), [(0, 18)]),
    ("Smith's car", [(0, 5, 'PERSON_NAME')], (), [(0, 7)]),
    ('208-864 Baker Street London NW1 6XE',
     [(0, 7, 'ADDRESS'), (8, 20, 'ADDRESS'), (21, 27, 'ADDRESS'), (28, 35, 'ADDRESS')], (), [(0, 20), (28, 35)]),
    # Generic words inside gold: under the `ignore` policy the street-type word and the particles are neither gold
    # nor false positives; under the default `count` policy they are gold like every other word.
    ('Go to Rue de la Paix 12 or the Hague', [(6, 23, 'ADDRESS'), (31, 36, 'CITY')], (), [(6, 9), (27, 30)]),
    ('Maria de la Cruz met Nguyen Van An', [(0, 16, 'PERSON_NAME'), (21, 34, 'PERSON_NAME')], (), [(6, 11), (21, 27)]),
]


@pytest.mark.parametrize('text,spans,ignore,intervals', CASES)
def test_score_document_matches_record_counts(text, spans, ignore, intervals, monkeypatch):
    monkeypatch.setenv(GENERIC_WORDS_ENV, IGNORE_GENERIC_WORDS)
    record = doc(text, spans, ignore)
    _, _, score = diagnose(record, intervals)
    expected = m.record_counts(record, BENCHMARK, None, s.Selection(tuple(intervals), 'gate', True))
    assert score.counts() == {k: expected[k] for k in d.RECONCILED_COUNTS}


@pytest.mark.parametrize('text,spans,ignore,intervals', CASES)
def test_score_document_matches_record_counts_under_the_default_count_policy(text, spans, ignore, intervals,
                                                                             monkeypatch):
    monkeypatch.delenv(GENERIC_WORDS_ENV, raising=False)
    record = doc(text, spans, ignore)
    _, _, score = diagnose(record, intervals)
    expected = m.record_counts(record, BENCHMARK, None, s.Selection(tuple(intervals), 'gate', True))
    assert score.counts() == {k: expected[k] for k in d.RECONCILED_COUNTS}


def test_fragments_of_one_word_are_separate_span_false_positives():
    intervals = [(0, 2), (4, 6), (9, 13)]
    _, lay, score = diagnose(doc('ab12cd34 John', [(9, 13, 'PERSON_NAME')]), intervals)
    assert (score.span_fp, score.token_fp) == (2, 1)
    (token,) = d.fp_token_rows(lay, score, 0.95)
    assert token['text'] == 'ab12cd34' and token['counted_runs'] == [0, 1]
    widened = d.score_document(lay, d.widen_to_tokens(lay, intervals))
    assert (widened.span_fp, widened.token_fp) == (1, 1)
    first, second = rows(doc('ab12cd34 John', [(9, 13, 'PERSON_NAME')]), intervals)
    assert (first['position'], second['position']) == (d.PREFIX, d.MIDDLE)
    assert first['runs_in_word'] == 2 and first['content'] == d.LETTERS and first['word'] == 'ab12cd34'


def test_selection_inside_a_gold_bearing_word_is_absorbed():
    _, _, score = diagnose(doc("Smith's car", [(0, 5, 'PERSON_NAME')]), [(0, 7)])
    (run,) = score.runs
    assert not run.counted and score.span_fp == 0 and score.token_fp == 0


def test_document_gold_keeps_raw_borders_and_matches_anchor_record():
    text = 'Mrs. Vernida Chikowore, 78-year-old, card **** 4821, born 1958.'
    card, year = text.index('**** 4821'), text.index('1958')
    record = doc(text, [(0, 22, 'PERSON_NAME'), (24, 35, 'AGE'), (card, card + 9, 'CREDIT_CARD'),
                        (year, year + 4, 'DOB')])
    gold = d.document_gold(record, BENCHMARK, {'PERSON_NAME'})
    by_label = {a.label: a for a in gold.annotations}
    assert by_label['PERSON_NAME'] == d.Annotation(5, 22, 0, 22, 'PERSON_NAME', d.GOLD)
    assert by_label['AGE'] == d.Annotation(24, 26, 24, 35, 'AGE', d.OUT_OF_SCOPE)
    assert by_label['CREDIT_CARD'].status == by_label['DOB'].status == d.RETIRED
    assert gold.gold() == ((5, 22),) and gold.gold(raw=True) == ((0, 22),)
    assert set(gold.ignored()) == {(24, 26), (card, card + 9), (year, year + 4)}


def test_left_honorific_spill_inside_the_raw_span():
    record = doc('Mrs. Vernida Chikowore arrived', [(0, 22, 'PERSON_NAME')])
    (row,) = rows(record, [(0, 22)])
    assert row['text'] == 'Mrs' and row['right_break'] == d.GOLD_SELECTED and row['right_sep'] == d.SEP_SPACE
    assert row['left_break'] == d.EDGE and row['line_start'] and row['gender_word']
    assert (row['raw_trim'], row['raw_label'], row['raw_status']) == ('left', 'PERSON_NAME', d.GOLD)
    assert (row['gold_distance'], row['gold_side'], row['gold_label']) == (0, 'left', 'PERSON_NAME')
    gold, lay, score = diagnose(record, [(0, 22)])
    (span,) = d.gold_span_rows(gold, lay, score, [0.0] * len(gold.text), 0.95)
    assert span['left_spill'] and not span['right_spill'] and span['trimmed_left'] == 'Mrs. '
    assert span['trimmed_left_selected'] and span['full']


def test_right_spill_after_a_speaker():
    (row,) = rows(doc('Aslı Korkmaz: Evet, tamam', [(0, 12, 'PERSON_NAME')]), [(0, 12), (14, 18)])
    assert row['text'] == 'Evet' and row['left_break'] == d.GOLD_SELECTED and row['left_sep'] == d.SEP_SPACE
    assert row['after_colon'] and row['after_speaker'] and row['gold_side'] == 'right'
    assert row['right_break'] == d.COPIED and not row['field_label']


def test_bridge_between_two_gold_spans():
    (row,) = rows(doc('John and Mary', [(0, 4, 'PERSON_NAME'), (9, 13, 'PERSON_NAME')]), [(0, 13)])
    assert (row['text'], row['left_break'], row['right_break']) == ('and', d.GOLD_SELECTED, d.GOLD_SELECTED)
    assert row['gold_side'] == 'both'


def test_spill_onto_an_out_of_scope_annotation():
    record = doc('At Harper Lane Marketing we', [(3, 24, 'ORGANIZATION')])
    (row,) = rows(record, [(0, 24)], kinds={'PERSON_NAME'})
    assert row['text'] == 'At' and row['right_break'] == d.IGNORED_SELECTED and not row['has_gold']
    assert row['gold_distance'] is None and row['annotation_distance'] == 0
    assert (row['annotation_status'], row['annotation_label']) == (d.OUT_OF_SCOPE, 'ORGANIZATION')


def test_number_prefix_and_field_labels():
    (row,) = rows(doc('Budget $50,000 for John', [(19, 23, 'PERSON_NAME')]), [(8, 10)])
    assert (row['text'], row['word'], row['position'], row['content']) == ('50', '50,000', d.PREFIX, d.DIGITS)
    assert not row['field_label'] and not row['age_expression']
    (tag,) = rows(doc('<city>Berlin</city>', [(6, 12, 'CITY')]), [(1, 5)])
    assert tag['bracket'] == d.ANGLE and tag['field_label']
    (key,) = rows(doc('State: ENG and John', [(15, 19, 'PERSON_NAME')]), [(0, 5)])
    assert key['field_label'] and key['case'] == d.TITLE
    (age,) = rows(doc('John is a 75-year-old man', [(0, 4, 'PERSON_NAME')]), [(10, 12)])
    assert age['age_expression']


def test_repeat_of_an_annotated_value_and_distance():
    (row,) = rows(doc('John met Smith. Later Smith left.', [(0, 4, 'PERSON_NAME'), (9, 14, 'PERSON_NAME')]),
                  [(22, 27)])
    assert (row['repeat_status'], row['repeat_label']) == (d.GOLD, 'PERSON_NAME')
    (far,) = rows(doc('John said that many more words come here now', [(0, 4, 'PERSON_NAME')]), [(41, 44)])
    assert (far['text'], far['gold_distance'], far['gold_side']) == ('now', 7, 'right')
    assert far['repeat_status'] is None


def test_diagnose_record_per_threshold_with_the_gate():
    gate = [[0, 4, 0.8], [4, 9, 0.01], [9, 13, 0.99]]
    record = doc('Call John now', [(5, 9, 'PERSON_NAME')], radar_copy_probabilities=json.dumps(gate))
    selections = {t: s.reconstruct(record, SYSTEM, copy_threshold=t, scoring_policy='mask_coverage')
                  for t in (0.95, 0.5)}
    gold = d.document_gold(record, BENCHMARK, None)
    result = d.diagnose_record(gold, {t: found.intervals for t, found in selections.items()}, gate)
    for t, found in selections.items():
        expected = m.record_counts(record, BENCHMARK, None, found)
        assert result.counts[t] == {k: expected[k] for k in d.RECONCILED_COUNTS}
    assert (result.counts[0.95]['span_fp'], result.counts[0.5]['span_fp']) == (1, 0)
    (run,) = [row for row in result.runs if row['counted']]
    assert (run['threshold'], run['text'], run['min_p']) == (0.95, 'Call', 0.8)
    assert result.profile == {('00', 0.8): 1, ('00', 0.95): 1}
    spans = {row['threshold']: row for row in result.gold_spans}
    assert spans[0.95]['left_spill'] and not spans[0.5]['left_spill'] and spans[0.5]['full']


def test_render_marks_gold_ignored_and_selected():
    text = 'Dr. John at Acme'
    rendered = d.render(text, set(range(4, 8)), {0, 1, 4, 5, 6, 7, 12, 13}, set(range(12, 16)), 0, len(text))
    assert rendered == '«Dr». ⟦«John»⟧ at ⟨«Ac»me⟩'


def test_buckets_and_bins():
    assert [d.distance_bucket(x) for x in (None, 0, 10, 11, 50, 51)] == ['no_gold', '00', '10', '11-20', '21-50', '51+']
    assert [d.p_bin(x) for x in (0.0, 0.049, 0.5, 0.94, 0.95, 0.9989, 0.999, 1.0)] == [0.0, 0.0, 0.5, 0.9, 0.95, 0.95,
                                                                                        0.999, 0.999]


def test_shard_reconciles_with_the_cache_and_merges(tmp_path):
    from src.detection_bench.commands import diagnose_masking_precision as script

    folder = tmp_path / BENCHMARK
    folder.mkdir()
    path = folder / f'documents.{SYSTEM}.jsonl'
    records = [doc('Call John now', [(5, 9, 'PERSON_NAME')], sample_id='a',
                   radar_copy_probabilities=json.dumps([[0, 4, 0.8], [4, 9, 0.01], [9, 13, 0.99]])),
               doc('no gold here', [], sample_id='b', radar_copy_probabilities=json.dumps([[0, 2, 0.6]]))]
    path.write_text(''.join(json.dumps(record) + '\n' for record in records))
    kinds = frozenset(claimed_scope(SYSTEM, PII_KINDS))
    cache = tmp_path / 'cache'
    s.evaluate_file(path, cache_dir=cache, copy_threshold=0.95, supported_types_only=True,
                    scoring_policy='mask_coverage')
    found, reason = script.find_cache(path, 0.95, kinds, len(records), cache_dir=cache)
    assert found is not None, reason
    assert script.find_cache(path, 0.5, kinds, len(records), cache_dir=cache)[0] is None
    offsets = script.line_offsets(path)
    assert script.plan_shards(offsets, 1, None) == [(0, 1), (1, 2)]
    out = tmp_path / 'out'
    (out / script.SHARD_DIR).mkdir(parents=True)
    task = script.ShardTask(BENCHMARK, path, 0, 0, len(records), 0, (0.95, 0.5), kinds, {0.95: found, 0.5: None}, out)
    summary = script.diagnose_shard(task)
    assert summary['checked'] == {'cache': 2, 'record_counts': 2}
    sizes = script.merge(out)
    documents = pd.read_parquet(out / 'documents.parquet')
    assert sizes['documents'] == 4 and set(documents.threshold) == {0.95, 0.5}
    runs = pd.read_parquet(out / 'fp_runs.parquet')
    assert set(runs.loc[runs.counted & runs.threshold.eq(0.95), 'text']) == {'Call', 'no'}
    assert not (out / script.SHARD_DIR).exists()


def _run(**overrides):
    row = dict(benchmark=BENCHMARK, line=0, threshold=0.95, run=0, counted=True, n_clean_tokens=1, position=d.WHOLE,
               content=d.LETTERS, left_break=d.COPIED, right_break=d.COPIED, raw_trim=None, gender_word=False,
               age_expression=False, field_label=False, bracket=None, word_key='word', run_key='word',
               repeat_status=None, has_gold=True)
    return {**row, **overrides}


def test_causes_follow_their_priority():
    from src.detection_bench.benchmarks import precision_diagnosis_report as rep

    runs = pd.DataFrame([
        _run(run=0, raw_trim='left', left_break=d.GOLD_SELECTED),
        _run(run=1, right_break=d.GOLD_SELECTED, gender_word=True),
        _run(run=2, left_break=d.IGNORED_SELECTED),
        _run(run=3, word_key='females', gender_word=True, field_label=True),
        _run(run=4, word_key='city', field_label=True, content=d.LETTERS),
        _run(run=5, word_key='50', run_key='50', content=d.DIGITS),
        _run(run=6, word_key='smith', run_key='smith'),
        _run(run=7, word_key='britain', run_key='britain'),
        _run(run=8, word_key='hello', run_key='hello'),
        _run(run=9, word_key='it', run_key='it'),
        _run(run=10, word_key='12', run_key='12', content=d.DIGITS, bracket='square'),
    ])
    annotations = pd.DataFrame([
        dict(benchmark=BENCHMARK, key='smith', label='PERSON_NAME', status=d.GOLD, unit='token', n=3),
        dict(benchmark=BENCHMARK, key='britain', label='COUNTRY', status=d.OUT_OF_SCOPE, unit='token', n=2),
        dict(benchmark=BENCHMARK, key='50', label='AGE', status=d.OUT_OF_SCOPE, unit='value', n=9),
        dict(benchmark=BENCHMARK, key='it', label='COUNTRY', status=d.GOLD, unit='value', n=9),
    ])
    assert list(rep.causes(runs, annotations)) == [rep.ANCHOR_TRIM, rep.GOLD_BORDER, rep.SCOPE_BORDER, rep.GENDER_AGE,
                                                    rep.MARKUP, rep.NUMBER, rep.GOLD_MISS, rep.OUT_OF_SCOPE_KIND,
                                                    rep.OTHER, rep.OTHER, rep.NUMBER]
    assert [rep.lookup_key(k) for k in ('it', 'ann', '张伟', '张')] == [False, True, True, False]
    elsewhere = rep.annotated_elsewhere(runs, annotations)
    assert list(elsewhere.elsewhere_label[6:8]) == ['PERSON_NAME', 'COUNTRY'] and not elsewhere.elsewhere_other[5]


def test_removal_keeps_a_token_while_another_of_its_runs_stands():
    from src.detection_bench.benchmarks import precision_diagnosis_report as rep

    documents = pd.DataFrame([dict(benchmark=BENCHMARK, line=0, threshold=0.95, span_tp=2, span_fp=2, token_tp=2,
                                   token_fp=2)])
    runs = pd.DataFrame([_run(run=0), _run(run=1)])
    tokens = pd.DataFrame([dict(benchmark=BENCHMARK, line=0, threshold=0.95, token=5, counted_runs=[0, 1]),
                           dict(benchmark=BENCHMARK, line=0, threshold=0.95, token=7, counted_runs=[0])])
    labels = pd.Series(pd.Categorical(['a', 'b'], categories=['a', 'b']), index=runs.index)
    gains = rep.removal_gains(documents, runs, tokens, labels, 0.95).set_index(['benchmark', 'removed'])
    removed_a = gains.loc[(rep.name(BENCHMARK), 'a')]
    assert (removed_a.span_fp_removed, removed_a.token_fp_removed) == (1, 1)
    assert removed_a.span_p == 2 / 3 and removed_a.token_p == 2 / 3
    assert gains.loc[(rep.POOLED, 'b')].token_fp_removed == 0
