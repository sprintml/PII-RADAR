import copy
import json

import pytest

from src.detection_bench.benchmarks import selection as s
from src.detection_bench.benchmarks.population_audit import audit_runs, inventory

BENCHMARK = 'pii_masking_300k_validation'


def record(source='DATE', label='DOB'):
    return dict(sample_id='same', text='2000-01-01', scrubbed_text='2000-01-01', language='en',
                spans=[dict(start=0, end=10, value='2000-01-01', source_label=source, label=label)])


@pytest.mark.parametrize('source,label', [('DATE', 'DATE'), ('BOD', 'DOB'), ('EMAIL', 'EMAIL')])
def test_source_authority_and_scoring(source, label):
    old = record(source, 'LEGACY')
    current = record(source, label)
    assert s.record_fingerprint(old, BENCHMARK) == s.record_fingerprint(current, BENCHMARK)
    assert s.record_counts(old, BENCHMARK, frozenset({'DOB', 'EMAIL'}), s.Selection((), 'test', True)) == s.record_counts(
        current, BENCHMARK, frozenset({'DOB', 'EMAIL'}), s.Selection((), 'test', True))
    assert old['spans'][0]['label'] == 'LEGACY'


@pytest.mark.parametrize('field', ['text', 'start', 'source_label', 'language', 'ignore_spans'])
def test_real_differences_survive(field):
    original = record()
    changed = copy.deepcopy(original)
    if field in ('start', 'source_label'):
        changed['spans'][0][field] = 1 if field == 'start' else 'BOD'
    else:
        changed[field] = [{'start': 0, 'end': 1}] if field == 'ignore_spans' else 'different'
    assert s.record_fingerprint(original, BENCHMARK) != s.record_fingerprint(changed, BENCHMARK)


def test_fallback():
    old, current = record(), record(label='DATE')
    assert s.record_fingerprint(old, 'unknown') != s.record_fingerprint(current, 'unknown')
    for r in (old, current):
        del r['spans'][0]['source_label']
    assert s.record_fingerprint(old, BENCHMARK) != s.record_fingerprint(current, BENCHMARK)


def test_audit_duplicates_and_unresolved(tmp_path, monkeypatch):
    from src.detection_bench.benchmarks import eval as bench
    from src.detection_bench.benchmarks import population_audit as audit
    from dataclasses import replace
    monkeypatch.setattr(bench, 'is_complete', lambda p: True)
    monkeypatch.setattr(audit, 'SPEC_BY_NAME', {BENCHMARK: replace(audit.SPEC_BY_NAME[BENCHMARK], expected_documents=3)})
    original = tmp_path / 'original' / BENCHMARK / 'documents.jsonl'
    run = tmp_path / 'runs' / BENCHMARK / 'documents.pplx.jsonl'
    for p in (original, run):
        p.parent.mkdir(parents=True)
    rows = [record(), record(), record('BOD')]
    original.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    rows[0] = record(label='DATE')
    run.write_text(''.join(json.dumps(r) + '\n' for r in reversed(rows)))
    kwargs = dict(benchmarks=[BENCHMARK], documents_dir=original.parent.parent, output=tmp_path/'audit.json',
                  cache_dir=tmp_path/'cache')
    report = audit_runs([run], ['pplx', 'missing'], **kwargs)
    result = next(r for r in report['runs'] if r['scrubber'] == 'pplx')
    assert result['status'] == 'resolved' and result['documents'] == 3
    assert result['raw_missing'] == 1 and result['normalized_missing'] == 0
    assert max(inventory(run, BENCHMARK)[1].values()) == 2
    # A second audit of unchanged files is served from the cache without reading them.
    with monkeypatch.context() as patch:
        patch.setattr(audit, 'inventory', lambda *args: pytest.fail('cached audit re-read a file'))
        assert audit_runs([run], ['pplx', 'missing'], **kwargs) == report
    run.write_text(json.dumps(rows[0]) + '\n')
    with pytest.raises(ValueError, match='Unresolved'):
        audit_runs([run], ['pplx'], **kwargs)


def test_cache_dependencies(monkeypatch):
    from pathlib import Path
    original = Path.read_bytes
    monkeypatch.setattr(s, 'tokenizer_info', lambda: {})
    s.policy_info.cache_clear()
    baseline = s.policy_info()
    try:
        for dependency in ('taxonomy.py', 'registry.py'):
            monkeypatch.setattr(Path, 'read_bytes', lambda p: original(p) + (b'changed' if p.name == dependency else b''))
            s.policy_info.cache_clear()
            assert s.policy_info()['code_sha256'] != baseline['code_sha256']
        assert baseline['fingerprint_policy'] == s.FINGERPRINT_POLICY
    finally:
        s.policy_info.cache_clear()


def test_evaluation_normalizes_before_matching_and_keeps_occurrences(tmp_path):
    import gzip
    from src.detection_bench.benchmarks.replacement import full_population
    directory = tmp_path / BENCHMARK
    directory.mkdir()
    results = []
    for system, label in [('pplx', 'DOB'), ('privacy_filter', 'DATE')]:
        path = directory / f'documents.{system}.jsonl'
        path.write_text((json.dumps(record(label=label)) + '\n') * 2)
        results.append(s.evaluate_file(path, cache_dir=tmp_path/'cache', mode='replacement',
                                       kinds=frozenset({'DOB'}), scope_systems=['pplx', 'privacy_filter']))
    frame, _ = full_population(results)
    assert frame['documents'].eq(2).all()
    with gzip.open(results[0]['records_path'], 'rt') as stream:
        rows = [json.loads(line) for line in stream]
    assert [r['occurrence'] for r in rows] == [0, 1]
    assert rows[0]['fingerprint'] == rows[1]['fingerprint']
    assert rows[0]['counts']['gold_spans'] == 0
