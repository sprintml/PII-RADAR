import pytest

from src.detection_bench.benchmarks import rewriter_eval as rw


def doc(text='John Smith went home', output='Alex Smith went home', spans=None, **extra):
    if spans is None:
        spans = [(0, 10, 'PERSON_NAME')]
    return dict(text=text, scrubbed_text=output, language='en', sample_id='1',
                spans=[dict(start=a, end=b, label=k, value=text[a:b]) for a, b, k in spans], **extra)


def test_partial_name_changes_only_the_edited_word():
    e = rw.reconstruct(doc(), 'privasis_cleaner')
    assert e.positions == set(range(4))
    assert (e.evidence, e.reason) == ('estimated_alignment', 'no_operation_evidence')


@pytest.mark.parametrize('source,output,label', [
    ('John Smith', 'JOHN  SMITH!', 'PERSON_NAME'),
    ('José', 'José', 'PERSON_NAME'),
    ('１２３４５６７８９０', '1234567890', 'PHONE'),
    ('123-456-7890', '(123) 4567890', 'PHONE'),
])
def test_formatting_only(source, output, label):
    r = doc(source, output, [(0, len(source), label)])
    assert not rw.reconstruct(r, 'privasis_cleaner').positions


def test_phone_regrouping_with_surrounding_edit():
    r = doc('Call 123-456-7890 today', 'Phone (123) 4567890 today', [(5, 17, 'PHONE')])
    assert rw.reconstruct(r, 'privasis_cleaner').positions == set(range(4))


def test_insertions_change_no_source_character():
    e = rw.reconstruct(doc('John Smith', 'John Smith Junior'), 'privasis_cleaner')
    assert not e.positions and e.inserted_tokens == 1


def test_broad_ledger_refines_actual_changes():
    text, output = 'Hello John Smith', 'Goodbye John Smith'
    r = doc(text, output, [(6, 16, 'PERSON_NAME')],
            anonymizer_replacements=[dict(original=text, replacement=output)])
    e = rw.reconstruct(r, 'anonymizer_4b')
    assert e.evidence == 'verified_replay'
    # Only 'Hello' changed (the character diff keeps the shared 'e'); the name the broad entry covers did not.
    assert e.positions == {0, 2, 3, 4}


def test_identity_and_malformed_ledgers():
    r = doc(output='John Smith went home', anonymizer_replacements=[dict(original='John Smith', replacement='John Smith')])
    assert rw.reconstruct(r, 'anonymizer_4b') == rw.Edits(frozenset(), 0, 'unchanged_output')
    r = doc(anonymizer_replacements='invalid json')
    e = rw.reconstruct(r, 'anonymizer_4b')
    assert e.evidence == 'estimated_alignment' and e.positions == set(range(4))


def test_delete_all_changes_every_substantive_character():
    text = 'John Smith went home'
    e = rw.reconstruct(doc(output=''), 'privasis_cleaner')
    assert e.positions == {i for i, c in enumerate(text) if c != ' '}


def test_annotation_blindness():
    r = doc(ignore_spans=[dict(start=11, end=20)])
    r['scrubbed_text'] = 'Alex Carter left town'
    e = rw.reconstruct(r, 'privasis_cleaner')
    assert rw.reconstruct({**r, 'spans': [], 'ignore_spans': []}, 'privasis_cleaner') == e


@pytest.mark.parametrize('system,column', [
    ('pii_radar', 'radar_replacements'),
    ('radar_lora_2x', 'radar_replacements'),
    ('openpipe_radar', 'openpipe_replacements'),
    ('gemma4_e4b_replace', 'llm_replacements'),
    ('qwen38_27b_replace', 'llm_replacements'),
])
def test_additional_rewriters_use_output_confirmed_ledgers(system, column):
    r = doc(**{column: [dict(original='John', replacement='Alex')]},
            radar_copy_probabilities=[[0, 10, .99]])
    e = rw.reconstruct(r, system)
    assert e.evidence == 'verified_replay' and e.positions == set(range(4))
    r['radar_copy_probabilities'] = [[0, 10, .01]]
    assert rw.reconstruct(r, system) == e
    r['scrubbed_text'] = r['text']
    assert not rw.reconstruct(r, system).positions


def test_shinrai_replays_its_ledger():
    r = doc(llm_replacements=[dict(original='John', replacement='Alex')])
    assert rw.reconstruct(r, 'shinrai_pii').evidence == 'verified_replay'


@pytest.mark.parametrize('system', ['radar', 'radar_lora_2x', 'openpipe_radar', 'gemma4_e4b_replace'])
def test_additional_rewriters_estimate_without_ledger(system):
    e = rw.reconstruct(doc(radar_copy_probabilities=[[0, 10, .01]]), system)
    assert e.evidence == 'estimated_alignment' and e.positions == set(range(4))
