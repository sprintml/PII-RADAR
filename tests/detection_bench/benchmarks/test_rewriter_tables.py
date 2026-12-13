import pandas as pd
import pytest

from src.detection_bench.benchmarks import rewriter_tables as t
from src.detection_bench.benchmarks.mask_coverage import POOLED_HEAD
from src.detection_bench.benchmarks.rewriter_eval import rates


def fixture():
    rows = []
    for benchmark, weight in [('nemotron_test', 10), ('redact_full', 1), ('spy_legal', 100)]:
        for system, tp in [('anonymizer_4b', 8), ('privasis_cleaner', 6)]:
            counts = dict(tp=tp * weight, fp=weight, fn=(10 - tp) * weight,
                          gold_entities=10 * weight, entity_changed=tp * weight, entity_strict=(tp - 1) * weight)
            rows.append(dict(benchmark=benchmark, scrubber=system, scope='per_system', method='primary',
                             **counts, **rates(counts)))
    return pd.DataFrame(rows)


def test_layout_ranking_incomplete_gold_and_missing_pool():
    tables = t.tables(fixture(), ['anonymizer_4b', 'privasis_cleaner', 'missing'])
    token = tables['token']
    assert 'System' in token and 'Precision & Recall & F1' in token
    # The pooled column group is headed by `mask_coverage.POOLED_HEAD`, as a header cell (not only in the caption).
    assert rf'\multicolumn{{3}}{{c}}{{{POOLED_HEAD}}}' in token
    assert '0.800' in token
    assert all(r'\textbf' not in table and r'\underline' not in table for table in tables.values())
    assert r'\textcolor{gray}{0.600}' not in token
    assert r'\textcolor{gray}' in token
    assert 'missing & -- & --' in token
    assert 'Strict recall & Any-edit recall' in tables['entity']
    assert r'\textbf{Recall} & \textbf{F1}' not in tables['entity']
    assert 'Anonymizer 4B' in token and 'Privasis Cleaner 0.6B (remove)' in token


def test_pool_uses_counts_and_excludes_incomplete_gold():
    frame = fixture()
    # First benchmark dominates pooling; this must not be a mean of benchmark rates.
    frame.loc[(frame.benchmark == 'redact_full') & (frame.scrubber == 'anonymizer_4b'), ['tp', 'fn']] = [0, 10]
    table = t.tables(frame, ['anonymizer_4b', 'privasis_cleaner'])['token']
    row = next(line for line in table.splitlines() if line.startswith('Anonymizer 4B &'))
    assert '0.727' in row  # 80 / 110, not (0.8 + 0) / 2 or 880 / 1110
    frame = frame[~((frame.benchmark == 'redact_full') & (frame.scrubber == 'anonymizer_4b'))]
    row = next(line for line in t.tables(frame, ['anonymizer_4b', 'privasis_cleaner'])['token'].splitlines()
               if line.startswith('Anonymizer 4B &'))
    assert row.endswith(r'-- & -- & -- \\')


def test_scope_and_duplicate_validation():
    with pytest.raises(ValueError, match='No scores'):
        t.tables(fixture(), ['anonymizer_4b'], scope='common')
    with pytest.raises(ValueError, match='Duplicate'):
        t.tables(pd.concat([fixture(), fixture()]), ['anonymizer_4b'])


def test_metric_tables_and_undefined_span_metrics():
    tables = t.tables(fixture(), ['anonymizer_4b'])
    for metric in ('precision', 'recall', 'f1'):
        table = tables[metric]
        assert r'\multicolumn{2}{c}{Nemotron}' in table
        assert table.count('Span level & Token level') == 4
        row = next(line for line in table.splitlines() if line.startswith('Anonymizer 4B &'))
        if metric == 'recall':
            assert row.startswith('Anonymizer 4B & 0.700 & 0.800')
            assert r'\textcolor{gray}' not in row
        else:
            assert row.startswith('Anonymizer 4B & -- & ')
