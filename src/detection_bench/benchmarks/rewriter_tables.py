"""Masking-notebook table layout for output-based rewriter metrics.

Presentation only: consumes exported counts, without changing evaluation caches.
"""
import math
from pathlib import Path

import pandas as pd

from . import mask_coverage as style
from .registry import SINGLE_PERSON_BENCHMARKS
from .rewriter_eval import rates
from ..common.latex import escape, latex_table, TableStyle
from ..common.paths import OUTPUTS_DIR
from ..common.plot_utils import FANCY_NAMES

COLUMNS = {
    'token': (('token_precision', 'Precision'), ('token_recall', 'Recall'), ('token_f1', 'F1')),
    'entity': (('entity_strict_recall', 'Strict recall'), ('entity_change_recall', 'Any-edit recall')),
}
AVERAGING_NAMES = {'micro': 'Micro (pooled counts)', 'macro_benchmark': 'Macro over benchmarks',
                   'macro_document': 'Macro over documents'}
NAMES = {**FANCY_NAMES, 'anonymizer_1_7b': 'Anonymizer 1.7B',
         'radar': 'PII-RADAR (radar)', 'radar_lora_2x': 'PII-RADAR (LoRA 2x)',
         'openpipe_radar': 'OpenPipe (replace)',
         'privasis_cleaner': 'Privasis Cleaner 0.6B (remove)',
         'privasis_cleaner_4b': 'Privasis Cleaner 4B (remove)'}


def _select(frame, scope, method):
    if scope not in ('per_system', 'common'):
        raise ValueError('scope must be per_system or common')
    selected = frame[frame.scope.eq(scope) & frame.method.eq(method)]
    if selected.empty:
        raise ValueError(f'No scores for {scope}/{method}')
    return selected


def _render(groups, systems, level, *, dimmed=(), caption, label):
    from ..common.latex import grey
    cells = {}
    for head, rows in groups.items():
        columns = (((('entity_strict_recall' if level == 'recall' else f'entity_{level}'), 'Span level'),
                    (f'token_{level}', 'Token level'))
                   if level in dict(style.COLUMN_HEADS) else COLUMNS[level])
        for metric, title in columns:
            values = [rows[system].get(metric, math.nan) if system in rows else math.nan for system in systems]
            ranked = ['--' if pd.isna(value) else f'{value:.3f}' for value in values]
            if head in dimmed and metric.endswith(('_precision', '_f1')):
                ranked = [grey(cell) if cell != '--' else cell for cell in ranked]
            cells[(head, *title) if isinstance(title, tuple) else (head, title)] = ranked
    frame = pd.DataFrame(cells, index=[NAMES.get(s, s) for s in systems])
    frame.index.name = 'System'
    frame.columns = pd.MultiIndex.from_tuples(frame.columns)
    return '% Requires xcolor\n' + latex_table(frame, escape_cells=False, caption=escape(caption), label=label,
                                                    style=TableStyle(bold_headers=False))


def _caption(level, scope, method):
    definition = ('Token-level rewriter edit coverage: precision, recall and F1 of substantive source-token edits. '
                  if level == 'token' else
                  'Entity-level rewriter edit coverage: strict recall requires an edit in every gold lexical '
                  'token; any-edit recall requires any substantive edit inside the entity. '
                  'Entity precision and F1 are not defined by this evaluation. ')
    return (definition + ('Category scopes are per system. ' if scope == 'per_system' else
                          'Categories are restricted to the shared supported set. ')
            + f'Evidence method: {method}. These are output-based estimates, not verified masking decisions. '
            'Documents without gold are excluded. Values use three decimals. ')


def tables(metrics, systems, *, scope='per_system', method='primary'):
    frame = _select(metrics, scope, method)
    if frame.duplicated(['benchmark', 'scrubber']).any():
        raise ValueError('Duplicate benchmark/system scores')
    benchmarks = sorted(frame.benchmark.unique())
    groups = {style.BENCHMARK_HEADS.get(b, b): block.set_index('scrubber').to_dict('index')
              for b in benchmarks for block in [frame[frame.benchmark.eq(b)]]}
    pooled = [b for b in benchmarks if b not in SINGLE_PERSON_BENCHMARKS]
    if pooled:
        values = {}
        for system in systems:
            subset = frame[frame.scrubber.eq(system) & frame.benchmark.isin(pooled)]
            if set(subset.benchmark) == set(pooled):
                counts = subset[['tp', 'fp', 'fn', 'gold_entities', 'entity_changed', 'entity_strict']].sum().to_dict()
                values[system] = rates(counts)
        groups[style.POOLED_HEAD] = values
    dimmed = {style.BENCHMARK_HEADS.get(b, b) for b in benchmarks if b in SINGLE_PERSON_BENCHMARKS}
    extra = (f'{style.POOLED_HEAD} pools counts over complete-gold benchmarks '
             f"({', '.join(style.BENCHMARK_HEADS.get(b, b) for b in pooled)}); missing runs have no total. "
             if pooled else '')
    return {level: _render(groups, systems, level, dimmed=dimmed,
                          caption=(_caption('entity' if level in dict(style.COLUMN_HEADS) else level, scope, method)
                                   + (f'Span and token {dict(style.COLUMN_HEADS).get(level, level)}; span recall is strict entity recall; '
                                      'undefined span precision and F1 are shown as --. ' if level in dict(style.COLUMN_HEADS) else '')) + extra +
                          ('Grey SPY and Privasis precision and F1 use incomplete gold. ' if dimmed else ''),
                          label=f'tab:benchmark-rewriter-{scope.replace("_", "-")}-{level}')
            for level in (*COLUMNS, *dict(style.COLUMN_HEADS))}


def cross_tables(summary, systems, *, scope='per_system', method='primary', population='complete_gold'):
    frame = _select(summary, scope, method)
    frame = frame[frame.population.eq(population)]
    if frame.empty:
        return {}
    if frame.benchmarks.nunique() != 1 or frame.duplicated(['averaging', 'scrubber']).any():
        raise ValueError('Mixed benchmark sets or duplicate cross-benchmark scores')
    groups = {head: frame[frame.averaging.eq(averaging)].set_index('scrubber').to_dict('index')
              for averaging, head in AVERAGING_NAMES.items()}
    extra = (f'Across {population.replace("_", " ")} benchmarks: {frame.benchmarks.iloc[0]}. '
             'Micro pools counts; macro over benchmarks averages benchmark scores; macro over documents '
             'averages per-document scores. ')
    return {level: _render(groups, systems, level,
                          dimmed=groups if population == 'all' else (),
                          caption=_caption(level, scope, method) + extra +
                          ('Grey precision and F1 include incomplete gold. ' if population == 'all' and level == 'token' else ''),
                          label=f'tab:benchmark-rewriter-cross-{population.replace("_", "-")}-{scope.replace("_", "-")}-{level}')
            for level in COLUMNS}


def write(reports, systems, *, scope='per_system', method='primary', output_dir=OUTPUTS_DIR, prefix='benchmark_rewriter'):
    """Write publication tables for one scope; return names and LaTeX for notebook display."""
    rendered = tables(reports['metrics'], systems, scope=scope, method=method)
    for population in ('all', 'complete_gold'):
        rendered.update({f'cross_{population}_{level}': table for level, table in
                         cross_tables(reports['cross'], systems, scope=scope, method=method, population=population).items()})
    suffix = '' if scope == 'per_system' else '_common'
    suffix += '' if method == 'primary' else f'_{method}'
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in rendered.items():
        (output_dir / f'{prefix}_{name}{suffix}.tex').write_text(table + '\n')
    (output_dir / f'{prefix}_tables{suffix}.tex').write_text('\n\n'.join(rendered.values()) + '\n')
    return rendered
