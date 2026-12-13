import copy
import json
import math
from pathlib import Path

import pytest

from src.detection_bench.benchmarks import rewriter_eval as rw


def doc(text='John Smith went home', output='Alex Smith went home', spans=None, **extra):
    if spans is None:
        spans = [(0, 10, 'PERSON_NAME')]
    return dict(text=text, scrubbed_text=output, language='en', sample_id='1',
                spans=[dict(start=a, end=b, label=k, value=text[a:b]) for a, b, k in spans], **extra)


def score(record, system='privasis_cleaner', kinds=None):
    return rw.score(record, 'test', kinds, rw.reconstruct(record, system))


def test_partial_name_and_retention():
    c = score(doc())
    assert (c['tp'], c['fn'], c['fp']) == (1, 1, 0)
    assert (c['entity_changed'], c['entity_strict']) == (1, 0)
    assert c['retained_partial'] == 1
    assert rw.rates(c)['token_recall'] == .5


@pytest.mark.parametrize('source,output,label', [
    ('John Smith', 'JOHN  SMITH!', 'PERSON_NAME'),
    ('José', 'Jose\u0301', 'PERSON_NAME'),
    ('１２３４５６７８９０', '1234567890', 'PHONE'),
    ('123-456-7890', '(123) 4567890', 'PHONE'),
])
def test_formatting_only(source, output, label):
    r = doc(source, output, [(0, len(source), label)])
    assert not rw.reconstruct(r, 'privasis_cleaner').positions
    assert score(r)['entity_changed'] == 0


def test_phone_regrouping_with_surrounding_edit():
    r = doc('Call 123-456-7890 today', 'Phone (123) 4567890 today', [(5, 17, 'PHONE')])
    c = score(r)
    assert c['entity_changed'] == 0
    assert c['retained_whole'] == 1
    assert c['fp'] == 1


def test_email_components_and_insertions():
    text = 'john.smith@gmail.com'
    c = score(doc(text, 'alex.smith@gmail.com', [(0, len(text), 'EMAIL')]))
    # ICU treats the dotted local part as one token. Token-level strict coverage
    # can therefore pass while the separate identifying-unit check finds Smith.
    assert c['entity_changed'] == 1 and c['entity_strict'] == 1
    assert c['retained_partial'] == 1
    r = doc('John Smith', 'John Smith Junior', [(0, 10, 'PERSON_NAME')])
    c = score(r)
    assert c['entity_changed'] == 0 and c['inserted_tokens'] == 1


def test_broad_ledger_refines_actual_changes():
    text, output = 'Hello John Smith', 'Goodbye John Smith'
    r = doc(text, output, [(6, 16, 'PERSON_NAME')],
            anonymizer_replacements=[dict(original=text, replacement=output)])
    e = rw.reconstruct(r, 'anonymizer_4b')
    assert e.evidence == 'verified_replay'
    c = score(r, 'anonymizer_4b')
    assert c['entity_changed'] == 0 and c['fp'] == 1


def test_identity_and_malformed_ledgers():
    r = doc(output='John Smith went home', anonymizer_replacements=[dict(original='John Smith', replacement='John Smith')])
    assert score(r, 'anonymizer_4b')['tp'] == 0
    r = doc(anonymizer_replacements='invalid json')
    assert rw.reconstruct(r, 'anonymizer_4b').evidence == 'estimated_alignment'
    assert score(r, 'anonymizer_4b')['tp'] == 1


def test_delete_all_has_precision_penalty():
    c = score(doc(output=''))
    assert rw.rates(c)['token_precision'] == .5
    assert c['entity_strict'] == 1
    assert c['clean_edited'] == c['clean_tokens'] == 2
    assert c['empty_output'] == 1


def test_repeated_and_moved_originals_are_disclosed():
    r = doc('John Smith met John Smith', 'Alex Carter met John Smith', [(0, 10, 'PERSON_NAME')])
    c = score(r)
    assert c['entity_strict'] == 1 and c['retained_whole'] == 1
    r = doc('John Smith went home', 'He went home. John Smith', [(0, 10, 'PERSON_NAME')])
    assert score(r)['retained_whole'] == 1


def test_ignored_overlap_no_gold_and_annotation_blindness():
    r = doc(ignore_spans=[dict(start=11, end=20)])
    r['scrubbed_text'] = 'Alex Carter left town'
    assert score(r)['fp'] == 0
    r['spans'] += copy.deepcopy(r['spans'])
    r['spans'].append(dict(start=0, end=4, label='PERSON_NAME'))
    c = score(r)
    assert c['tp'] == 2 and c['gold_entities'] == 2
    e = rw.reconstruct(r, 'privasis_cleaner')
    other = {**r, 'spans': [], 'ignore_spans': []}
    assert rw.reconstruct(other, 'privasis_cleaner') == e
    c = score(other)
    assert c['gold_entities'] == 0 and c['fp'] == 4
    assert math.isnan(rw.rates(c)['token_recall'])


def make_files(tmp_path, records):
    root = tmp_path / 'test'
    root.mkdir(exist_ok=True)
    original = root / 'documents.jsonl'
    original.write_text(''.join(json.dumps(r) + '\n' for r in records))
    paths = []
    for system in ('anonymizer_4b', 'privasis_cleaner'):
        p = root / f'documents.{system}.jsonl'
        p.write_text(original.read_text())
        paths.append(p)
    ref = rw.reference_population(original, 'test')
    return paths, ref


def evaluate(paths, ref, tmp_path, **kwargs):
    return [rw.evaluate_file(p, common_kinds={'PERSON_NAME'}, reference=ref,
                            cache_dir=tmp_path / 'cache', **kwargs) for p in paths]


def test_cache_population_and_paired_denominators(tmp_path):
    paths, ref = make_files(tmp_path, [doc(), doc(sample_id_override='unused')])
    results = evaluate(paths, ref, tmp_path)
    assert results == evaluate(paths, ref, tmp_path)
    reports = rw.build_reports(results)
    assert set(reports['coverage'].comparison_documents) == {2}
    main = reports['metrics'].query("method == 'primary' and scope == 'common'")
    assert set(main.tp) == {2} and set(main.fn) == {2}
    cross = reports['cross'].query("method == 'primary' and scope == 'common' and averaging == 'micro'")
    assert set(cross.token_recall) == {.5}
    # Missing output is unavailable, and the corresponding duplicate occurrence is
    # excluded from both systems rather than changing only one denominator.
    records = [json.loads(line) for line in paths[0].read_text().splitlines()]
    records[0].pop('scrubbed_text')
    paths[0].write_text(''.join(json.dumps(r) + '\n' for r in records))
    changed = evaluate(paths, ref, tmp_path)
    assert changed[0]['records_path'] != results[0]['records_path']
    reports = rw.build_reports(changed)
    assert set(reports['coverage'].comparison_documents) == {1}
    assert reports['coverage'].unavailable_documents.sum() == 1
    # Original annotation changes must fail the population audit.
    records[0]['spans'][0]['end'] = 4
    paths[0].write_text(''.join(json.dumps(r) + '\n' for r in records))
    with pytest.raises(ValueError, match='population mismatch'):
        evaluate(paths, ref, tmp_path)


def test_no_gold_preservation_and_macro(tmp_path):
    no_gold = doc('Hello there', 'Goodbye friend', [])
    paths, ref = make_files(tmp_path, [doc(), no_gold])
    reports = rw.build_reports(evaluate(paths, ref, tmp_path))
    main = reports['metrics'].query("method == 'primary' and scope == 'common'")
    assert set(main.scored_documents) == {1}
    assert set(main.no_gold_documents) == {1}
    assert set(main.non_pii_edit_rate) == {.5}
    assert set(main.token_recall_macro_document) == {.5}


def test_build_notebook_and_missing_runs(tmp_path):
    from src.detection_bench.commands._build_benchmark_rewriter_eval_nb import build
    notebook = build()
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), '<notebook>', 'exec')
    paths, _ = make_files(tmp_path, [doc()])
    results, inventory = rw.evaluate_paths(paths[:1], systems=['anonymizer_4b', 'privasis_cleaner'],
                                          benchmarks=['test'], workers=1, documents_dir=tmp_path,
                                          cache_dir=tmp_path / 'cache')
    assert list(inventory.status) == ['complete', 'missing']
    reports = rw.build_reports(results, systems=['anonymizer_4b', 'privasis_cleaner'])
    assert reports['cross'].empty
    assert rw.write_reports(reports, tmp_path / 'reports')


@pytest.mark.parametrize('system,column', [
    pytest.param('radar', 'radar_replacements', marks=pytest.mark.xfail(
        strict=True, reason="stale in the source: the bare 'radar' tag is not an included system, there as here")),
    ('radar_lora_2x', 'radar_replacements'),
    ('openpipe_radar', 'openpipe_replacements'),
    ('gemma4_e4b_replace', 'llm_replacements'),
    ('qwen38_27b_replace', 'llm_replacements'),
])
def test_additional_rewriters_use_output_confirmed_ledgers(system, column):
    assert rw.included_system(system)
    r = doc(**{column: [dict(original='John', replacement='Alex')]},
            radar_copy_probabilities=[[0, 10, .99]])
    e = rw.reconstruct(r, system)
    assert e.evidence == 'verified_replay'
    assert score(r, system)['tp'] == 1
    r['radar_copy_probabilities'] = [[0, 10, .01]]
    assert rw.reconstruct(r, system) == e
    r['scrubbed_text'] = r['text']
    assert score(r, system)['tp'] == 0


def test_shinrai_replays_its_ledger_but_stays_out_of_the_shared_tables():
    assert not rw.included_system('shinrai_pii')
    r = doc(llm_replacements=[dict(original='John', replacement='Alex')])
    assert rw.reconstruct(r, 'shinrai_pii').evidence == 'verified_replay'


@pytest.mark.parametrize('system', ['radar', 'radar_lora_2x', 'openpipe_radar', 'gemma4_e4b_replace'])
def test_additional_rewriters_estimate_without_ledger(system):
    e = rw.reconstruct(doc(radar_copy_probabilities=[[0, 10, .01]]), system)
    assert e.evidence == 'estimated_alignment'
    assert score(doc(), system)['tp'] == 1
