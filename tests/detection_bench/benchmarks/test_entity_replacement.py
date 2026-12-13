import math

import pytest

from src.detection_bench.benchmarks import entity_replacement as e, replacement as r, selection as s

# The `scoring_policy` an entity-replacement cache header records.
POLICY = 'entity_replacement_v1'


def record(text, output, spans):
    return dict(text=text, scrubbed_text=output, language='en',
                spans=[dict(start=a, end=b, label=label, value=text[a:b]) for a, b, label in spans])


def score(text, output, spans, operations=None, kinds=None):
    doc = record(text, output, spans)
    evidence = s.Selection((), 'confirmed_replacement' if operations is not None else 'token_diff',
                           operations is not None, operations=tuple(operations or ()))
    return e.record_counts(doc, 'privasis_zero_hard', kinds, evidence)


@pytest.mark.parametrize('output', ['Alex Smith', '[MASKED_PERSON]', ''])
@pytest.mark.parametrize('verified', [True, False])
def test_name_replacement(output, verified):
    counts = score('John Smith', output, [(0, 10, 'PERSON_NAME')],
                   [(0, 10, output)] if verified else None)
    assert counts['span_tp'] == 1
    assert counts['token_tp'] == 2
    assert counts['char_tp'] == 9
    assert all(counts[f'{level}_fn'] == counts[f'{level}_fp'] == 0 for level in s.LEVELS)


@pytest.mark.parametrize('source,target,label', [
    ('John Smith', 'JOHN SMITH', 'PERSON_NAME'),
    ('John Smith', 'John   Smith', 'PERSON_NAME'),
    ('John Smith', 'John Smith', 'PERSON_NAME'),
    ('José', 'Jose\u0301', 'PERSON_NAME'),
    ('가', '\u1100\u1161', 'PERSON_NAME'),
    ('１２３４５６７８９０', '1234567890', 'PHONE'),
    ('123-456-7890', '(123) 456 7890', 'PHONE'),
])
@pytest.mark.parametrize('verified', [True, False])
def test_no_substantive_change(source, target, label, verified):
    assert not e.changed_positions(source, target)
    counts = score(source, target, [(0, len(source), label)],
                   [(0, len(source), target)] if verified else None)
    assert counts['span_tp'] == 0
    assert counts['span_fn'] == 1


def test_email_all_source_weight():
    source, target = 'john.smith@gmail.com', 'alexsmith@gmail.com'
    counts = score(source, target, [(0, len(source), 'EMAIL')])
    assert counts['span_tp'] == 1
    assert counts['token_tp'] == len(e.lexical_tokens(source))
    assert counts['token_fn'] == 0
    assert counts['char_tp'] == sum(e.substantive(c) for c in source)


def test_clean_edit_penalty_and_operation_size():
    source, target = 'Hello John Smith', 'Goodbye Alex Smith'
    small = [(0, 5, 'Goodbye'), (6, 10, 'Alex')]
    broad = [(0, len(source), target)]
    counts = [score(source, target, [(6, 16, 'PERSON_NAME')], ops) for ops in [None, small, broad]]
    assert counts[0] == counts[1] == counts[2]
    c = counts[0]
    assert (c['span_tp'], c['span_fp'], c['token_tp'], c['token_fp'], c['char_fp']) == (1, 1, 2, 1, 5)
    out = r.aggregate([c])
    assert out['span_recall_micro'] == 1
    assert out['token_precision_micro'] == pytest.approx(2 / 3)
    assert out['token_f1_micro'] == .8


def test_broad_operation_does_not_credit_unchanged_entity():
    counts = score('Hello John Smith', 'Goodbye John Smith', [(6, 16, 'PERSON_NAME')],
                   [(0, 16, 'Goodbye John Smith')])
    assert counts['span_fn'] == 1 and counts['span_tp'] == 0
    assert counts['span_fp'] == 1


def test_only_annotated_occurrence_counts():
    c = score('John Smith met John Smith', 'John Smith met Alex Smith', [(0, 10, 'PERSON_NAME')],
              [(15, 25, 'Alex Smith')])
    assert c['span_tp'] == 0 and c['span_fn'] == 1
    assert c['span_fp'] == 1


def test_no_merged_entities_duplicate_and_overlapping_weights():
    text = 'John Smith'
    c = score(text, 'Alex Carter', [(0, 4, 'PERSON_NAME'), (5, 10, 'PERSON_NAME'),
                                    (0, 10, 'PERSON_NAME'), (0, 10, 'PERSON_NAME')])
    assert c['gold_spans'] == 3 and c['span_tp'] == 3
    assert c['token_tp'] == 4


def test_scope_ignored_and_empty_gold():
    doc = record('John Smith foo@example.com', 'Alex Smith bar@example.com',
                 [(0, 10, 'PERSON_NAME'), (11, 26, 'EMAIL')])
    selection = s.Selection((), 'token_diff', False)
    c = e.record_counts(doc, 'privasis_zero_hard', {'PERSON_NAME'}, selection)
    assert c['span_tp'] == 1 and c['span_fp'] == 0
    c = e.record_counts(doc, 'privasis_zero_hard', set(), selection)
    out = r.aggregate([c])
    assert out['excluded_no_gold_documents'] == 1
    assert math.isnan(out['span_recall_micro'])


def test_insertions_do_not_credit_source():
    c = score('John Smith', 'John Smith Jr', [(0, 10, 'PERSON_NAME')])
    assert c['span_tp'] == 0


@pytest.mark.parametrize('text,language', [('John, Smith!', 'en'), ('王小明，北京。', 'zh'), ('José García', 'es')])
def test_lexical_tokens_exclude_standalone_punctuation(text, language):
    tokens = e.lexical_tokens(text, language)
    assert tokens
    assert all(any(char.isalnum() for char in text[a:b]) for a, b in tokens)


def test_cache_policies_separate(tmp_path):
    import json
    folder = tmp_path / 'privasis_zero_hard'
    folder.mkdir()
    path = folder / 'documents.radar_lora64.jsonl'
    doc = record('John Smith', 'Alex Smith', [(0, 10, 'PERSON_NAME')])
    doc['radar_copy_probabilities'] = [[0, 10, .1]]
    path.write_text(json.dumps(doc) + '\n')
    exact = s.evaluate_file(path, cache_dir=tmp_path / 'cache', mode='replacement')
    entity = s.evaluate_file(path, cache_dir=tmp_path / 'cache', mode='replacement', scoring_policy='entity_replacement')
    assert exact['records_path'] != entity['records_path']
    assert entity['header']['scoring_policy'] == POLICY
    assert s.evaluate_file(path, cache_dir=tmp_path / 'cache', mode='replacement', scoring_policy='entity_replacement') == entity
    assert entity['counts']['verified']['token_tp'] == 2
    with pytest.raises(ValueError, match='requires replacement mode'):
        s.evaluate_file(path, scoring_policy='entity_replacement')


@pytest.mark.parametrize('target', ['Jxohn Smith', 'John Smithson'])
@pytest.mark.parametrize('verified', [True, False])
def test_inserted_letter_changes_existing_word(target, verified):
    c = score('John Smith', target, [(0, 10, 'PERSON_NAME')],
              [(0, 10, target)] if verified else None)
    assert c['span_tp'] == 1 and c['token_tp'] == 2


def test_broad_pure_word_insertion_stays_diagnostic():
    c = score('John Smith', 'John Smith Jr', [(0, 10, 'PERSON_NAME')],
              [(0, 10, 'John Smith Jr')])
    assert c['span_tp'] == 0


def test_partial_mask_and_partial_rewrite_get_same_entity_credit():
    gold = [(0, 10, 'PERSON_NAME')]
    mask = score('John Smith', '[MASKED_PERSON] Smith', gold, [(0, 4, '[MASKED_PERSON]')])
    rewrite = score('John Smith', 'Alex Smith', gold, [(0, 4, 'Alex')])
    assert mask == rewrite
    assert mask['token_tp'] == 2


def test_cli_summary_excludes_no_gold_predictions(tmp_path):
    import gzip
    import json
    from src.detection_bench.commands.eval_selection import entity_summary_frame
    counts = [score('John Smith', 'Alex Smith', [(0, 10, 'PERSON_NAME')]),
              score('Hello there', 'Goodbye everyone', [])]
    path = tmp_path / 'counts.gz'
    with gzip.open(path, 'wt') as f:
        for c in counts:
            f.write(json.dumps({'counts': c}) + '\n')
    frame = entity_summary_frame([dict(records_path=path, benchmark='privasis_zero_hard', scrubber='radar_lora64',
                                      header=dict(kinds=['PERSON_NAME'], scoring_policy=POLICY))])
    row = frame.iloc[0]
    assert row.documents == 2 and row.scored_documents == 1 and row.excluded_no_gold_documents == 1
    assert row.span_precision_micro == row.span_recall_micro == row.span_f1_micro == 1
    assert row.scoring_policy == POLICY
