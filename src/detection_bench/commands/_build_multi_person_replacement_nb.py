"""Build notebooks/multi_person_replacement_eval.ipynb: the rewriters' outputs on documents naming several people.

    uv run python -m src.detection_bench.commands._build_multi_person_replacement_nb

Every cell is generated here, so a change to the notebook is a change to this file followed by a rebuild
(`sync_cells` rewrites the cells of one prefix and keeps the rest, like `_build_benchmark_eval_nb.py`).
"""

from __future__ import annotations

import json
from pathlib import Path

TARGET = Path("notebooks/multi_person_replacement_eval.ipynb")

MAGIC = """%cd ..
%load_ext autoreload
%autoreload 2
"""

CELLS = [
('markdown', """# Rewriting documents that name several people

A one-profile PII-RADAR (`pii_radar`, `radar_benchmaxx_v2pool`) conditions every document on one sampled identity,
so every person it names is rewritten towards the same surrogate: two names become one, two e-mails one. PII-RADAR revision
`multiperson` (`pii_radar_multipersonal`, export 10-21) reads four profiles per prefix, one per line, and is trained to write
person k (order of first mention) from line (k-1) mod 4 + 1. This notebook reads what each system did on the benchmark
documents whose gold names two or more people (`src/detection_bench/benchmarks/persons.py`: name mentions grouped by containment), with
the single-person documents of the same benchmarks as the control (the first `CONTROL_PER_BENCHMARK` of them by
position, a fixed choice).

Per gold span the outcome and surrogate are the span eval's own (`radar.classify_span`), with two readings on top
(`src/detection_bench/benchmarks/multi_person_eval.py`): the *person* a name span belongs to, and the profile *line* a regenerated
surrogate was written from (`radar_conditioning.match_profile` against each line alone, exact or reformatted).

- **Outcome shares**: kept / removed / placeholder / regenerated / ambiguous, multi-person vs single-person documents.
- **Collapse**: among the documents with two or more distinct gold values of a kind (names and the identity kinds), the
  share where fewer distinct values remain after the rewrite, over the spans that still stand for a value (kept or
  regenerated), and the mean ratio of distinct values after to before.
- **Person geometry** (multi-person documents): the share of name mentions a line could be read off, the lines used,
  the share of persons whose mentions all sit on one line, the share on their own line (person k on line k), and the
  share of documents where two persons share a line.

Tables go to `outputs/detection_bench/multi_person_replacement/` as CSV and LaTeX, figures as PDF and PNG."""),
('code', """from pathlib import Path
import os
import pandas as pd
from IPython.display import display
from src.detection_bench.benchmarks import multi_person_eval as mp
from src.detection_bench.benchmarks import persons
from src.detection_bench.benchmarks.eval import is_complete
from src.detection_bench.benchmarks.registry import EVAL_BENCHMARK_NAMES
from src.detection_bench.common.latex import latex_table
from src.detection_bench.common.paths import OUTPUTS_DIR, SCRUBBED_DIR
from src.detection_bench.common.plot_utils import COLOR_BY_SCRUBBER, FANCY_NAMES, setup_matplotlib
setup_matplotlib()
SYSTEMS = ['pii_radar', 'radar_benchmaxx_v2pool', 'pii_radar_multipersonal']
MIN_PERSONS = 2
CONTROL_PER_BENCHMARK = 2000
WORKERS = int(os.environ.get('BENCHMARK_EVAL_WORKERS', '4'))
FORCE = os.environ.get('BENCHMARK_EVAL_FORCE', '0') == '1'
OUT = OUTPUTS_DIR / 'multi_person_replacement'
OUT.mkdir(parents=True, exist_ok=True)
NAMES = {**FANCY_NAMES, **{s: s for s in SYSTEMS if s not in FANCY_NAMES}}
def save(frame, stem, *, caption, label, index=None):
    frame.to_csv(OUT / f'{stem}.csv', index=False)
    table = frame if index is None else frame.set_index(index)
    (OUT / f'{stem}.tex').write_text(latex_table(table.round(3).astype(str), caption=caption, label=label))
    return frame"""),
('markdown', """## Population
One row per benchmark document from the persons tables (`persons.load_frames`, cached parquet): the documents whose
gold names `MIN_PERSONS` or more people are the multi-person set, the first `CONTROL_PER_BENCHMARK` single-person
documents of each benchmark are the control. SPY's gold annotates one person per document, so it holds no multi-person
documents and is left out."""),
('code', """frame = persons.load_frames(workers=WORKERS)
multi = frame[frame[persons.PERSONS].ge(MIN_PERSONS)]
single = (frame[frame[persons.PERSONS].eq(1)].sort_values([persons.BENCHMARK, persons.POSITION])
          .groupby(persons.BENCHMARK, sort=False).head(CONTROL_PER_BENCHMARK))
selected = pd.concat([multi, single], ignore_index=True)
population = mp.population(selected)
BENCHMARKS = [b for b in EVAL_BENCHMARK_NAMES if b in population and len(multi[multi[persons.BENCHMARK].eq(b)])]
population = {b: population[b] for b in BENCHMARKS}
display(pd.DataFrame([dict(benchmark=b, documents=int(frame[persons.BENCHMARK].eq(b).sum()),
                           multi_person=int(multi[persons.BENCHMARK].eq(b).sum()),
                           control=int(single[persons.BENCHMARK].eq(b).sum()),
                           max_persons=int(multi.loc[multi[persons.BENCHMARK].eq(b), persons.PERSONS].max()))
                      for b in BENCHMARKS]))
paths = [SCRUBBED_DIR / b / f'documents.{s}.jsonl' for b in BENCHMARKS for s in SYSTEMS]
missing = [str(p) for p in paths if not p.exists() or not is_complete(p)]
print('Missing or incomplete runs:', missing)
paths = [p for p in paths if str(p) not in missing]
tables = mp.load_many(paths, population, workers=WORKERS, force=FORCE)
spans, documents = tables.spans, tables.documents
print(f'{len(documents)} document rows, {len(spans)} span rows over {documents[mp.SCRUBBER].nunique()} systems')"""),
('markdown', """## Outcome shares
What stands in each gold span's place, on the multi-person documents and on the control."""),
('code', """outcomes = mp.outcome_shares(spans, min_persons=MIN_PERSONS)
outcomes[mp.SCRUBBER] = outcomes[mp.SCRUBBER].map(NAMES)
save(outcomes, 'outcome_shares', caption='Outcome shares on multi-person and single-person documents.',
     label='tab:multi-person-outcomes', index=[mp.BENCHMARK, mp.SUBSET, mp.SCRUBBER])
with pd.option_context('display.max_rows', None):
    display(outcomes.round(3))"""),
('markdown', """## Persons before and after the rewrite
How many people the gold names and how many the rewritten text names, both counted the way `persons.count_persons`
counts, over the same name spans. A gold name span enters only when it is a clean name (one line, no digit, `@`, URL
or phrase: Privasis' `Katen Sok (Member #811)` holds a name and an ID in one span) and the ledger resolved its outcome
(not ambiguous); the rest are left out of both counts, so the subset here is by `persons_before`. After the rewrite a
kept span holds its value, a regenerated one the name part of its surrogate (`7 Ignaz Hell` reads `Ignaz Hell`), and a
removed span or a surrogate with no name in it (`I`, an e-mail) names nobody. `preserved` is the share of documents
whose count survives, `merged` where fewer people remain (two people under one name), `split` where more (one person
under two names)."""),
('code', """persons_table = mp.persons_shares(documents, min_persons=MIN_PERSONS)
pooled_persons = mp.persons_shares(documents.assign(**{mp.BENCHMARK: 'pooled'}), min_persons=MIN_PERSONS)
persons_table = pd.concat([persons_table, pooled_persons], ignore_index=True)
persons_table[mp.SCRUBBER] = persons_table[mp.SCRUBBER].map(NAMES)
save(persons_table, 'persons', caption='People named before and after the rewrite.', label='tab:multi-person-persons',
     index=[mp.BENCHMARK, mp.SUBSET, mp.SCRUBBER])
with pd.option_context('display.max_rows', None, 'display.width', 200):
    display(persons_table.round(3))
crosstabs = {s: mp.persons_crosstab(documents, s) for s in SYSTEMS}
for s, table in crosstabs.items():
    print(NAMES[s])
    display(table.round(3))
    table.reset_index().to_csv(OUT / f'persons_crosstab_{s}.csv', index=False)"""),
('markdown', """Two heatmaps per system, persons before (rows) against persons after (columns): row shares, then document
counts. The after count can exceed four, the prefix's lines, because nothing caps it at the lines: a name the copy
gate keeps stays the original person, and a half-rewritten name (a profile given name with the original surname, an
initial with a profile surname) reads as a person of its own. A row of `5+` before can therefore stay `5+` after."""),
('code', """import matplotlib.pyplot as plt
import seaborn as sns
plot = (persons_table[persons_table[mp.BENCHMARK].eq('pooled') & persons_table[mp.SUBSET].eq(mp.MULTI)]
        .melt(id_vars=[mp.SCRUBBER], value_vars=['preserved', 'merged', 'split'], var_name='fate', value_name='share'))
palette = {NAMES[s]: COLOR_BY_SCRUBBER.get(s) for s in SYSTEMS}
fig, ax = plt.subplots(figsize=(4.2, 3.2))
sns.barplot(plot, x='fate', y='share', hue=mp.SCRUBBER, palette=palette, ax=ax)
ax.set_ylabel('multi-person documents'); ax.set_xlabel(''); ax.legend(title=None, fontsize=8)
fig.tight_layout()
for suffix in ('pdf', 'png'):
    fig.savefig(OUT / f'persons_fate_pooled.{suffix}', bbox_inches='tight')
plt.show()
counts = {s: mp.persons_crosstab(documents, s, shares=False) for s in SYSTEMS}
for stem, tables, fmt, vmax, bar in (('persons_heatmap_shares', crosstabs, '.2f', 1, 'share of row'),
                                     ('persons_heatmap_counts', counts, 'd', None, 'documents')):
    fig, axes = plt.subplots(1, len(SYSTEMS), figsize=(4.2 * len(SYSTEMS), 3.6))
    for ax, (s, table) in zip(axes, tables.items()):
        sns.heatmap(table, vmin=0, vmax=vmax, cmap='Blues', annot=True, fmt=fmt, annot_kws={'fontsize': 7},
                    cbar=ax is axes[-1], cbar_kws={'label': bar}, ax=ax)
        ax.set_title(NAMES[s], fontsize=9); ax.set_xlabel('persons after'); ax.set_ylabel('persons before')
    for suffix in ('pdf', 'png'):
        fig.savefig(OUT / f'{stem}.{suffix}', bbox_inches='tight')
    plt.show()
for s, table in counts.items():
    table.reset_index().to_csv(OUT / f'persons_crosstab_counts_{s}.csv', index=False)"""),
('markdown', """## Collapse
Per kind, among the documents with two or more distinct gold values of it: the share of documents where the rewrite
left fewer distinct values (`collapsed`) and the mean ratio of distinct values after to before (`distinct_ratio`, 1 =
every value kept apart). `pooled` is the micro reading over the benchmarks."""),
('code', """collapse = mp.collapse_shares(documents, min_persons=MIN_PERSONS)
pooled = mp.collapse_shares(documents.assign(**{mp.BENCHMARK: 'pooled'}), min_persons=MIN_PERSONS)
collapse = pd.concat([collapse, pooled], ignore_index=True)
collapse[mp.SCRUBBER] = collapse[mp.SCRUBBER].map(NAMES)
save(collapse, 'collapse', caption='Identity collapse per kind.', label='tab:multi-person-collapse',
     index=[mp.BENCHMARK, mp.SUBSET, 'kind', mp.SCRUBBER])
collapse_pivot = (collapse[collapse[mp.SUBSET].eq(mp.MULTI)]
                  .pivot_table(index=[mp.BENCHMARK, 'kind'], columns=mp.SCRUBBER, values='collapsed'))
save(collapse_pivot.reset_index(), 'collapse_multi_pivot', caption='Share of multi-person documents whose values of a kind collapsed.',
     label='tab:multi-person-collapse-pivot', index=[mp.BENCHMARK, 'kind'])
with pd.option_context('display.max_rows', None):
    display(collapse_pivot.round(3))
    display(collapse[collapse[mp.BENCHMARK].eq('pooled')].round(3))"""),
('code', """import matplotlib.pyplot as plt
import seaborn as sns
plot = collapse[collapse[mp.BENCHMARK].eq('pooled') & collapse[mp.SUBSET].eq(mp.MULTI)]
palette = {NAMES[s]: COLOR_BY_SCRUBBER.get(s) for s in SYSTEMS}
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
sns.barplot(plot, x='kind', y='collapsed', hue=mp.SCRUBBER, palette=palette, ax=axes[0])
axes[0].set_ylabel('documents collapsed'); axes[0].set_xlabel(''); axes[0].tick_params(axis='x', rotation=45)
sns.barplot(plot, x='kind', y='distinct_ratio', hue=mp.SCRUBBER, palette=palette, ax=axes[1], legend=False)
axes[1].set_ylabel('distinct after / before'); axes[1].set_xlabel(''); axes[1].tick_params(axis='x', rotation=45)
axes[0].legend(title=None, fontsize=8)
fig.tight_layout()
for suffix in ('pdf', 'png'):
    fig.savefig(OUT / f'collapse_pooled.{suffix}', bbox_inches='tight')
plt.show()"""),
('markdown', """## Person geometry
On the multi-person documents: which line each person's name surrogates were read off. A one-profile system has one
line, so every person sits on it (`persons_on_one_line` is trivially high, `documents_sharing_a_line` too); the
four-line system should spread persons over lines, in order."""),
('code', """geometry = mp.geometry_shares(documents, min_persons=MIN_PERSONS)
pooled_geometry = mp.geometry_shares(documents.assign(**{mp.BENCHMARK: 'pooled'}), min_persons=MIN_PERSONS)
geometry = pd.concat([geometry, pooled_geometry], ignore_index=True)
geometry[mp.SCRUBBER] = geometry[mp.SCRUBBER].map(NAMES)
save(geometry, 'geometry', caption='Where the name surrogates of multi-person documents were read off.',
     label='tab:multi-person-geometry', index=[mp.BENCHMARK, mp.SCRUBBER])
with pd.option_context('display.max_rows', None, 'display.width', 200):
    display(geometry.round(3))
lines_used = (documents[documents[mp.PERSONS].ge(MIN_PERSONS) & documents[mp.PERSONS_ATTRIBUTED].ge(1)]
              .groupby([mp.SCRUBBER, mp.LINES_USED]).size().unstack(mp.LINES_USED, fill_value=0))
lines_used.index = lines_used.index.map(NAMES)
display(lines_used.div(lines_used.sum(axis=1), axis=0).round(3))"""),
('markdown', """## Examples
A few multi-person documents under the four-line system: the persons, the lines, and what each name became."""),
('code', """examples = documents[documents[mp.SCRUBBER].eq('pii_radar_multipersonal') & documents[mp.PERSONS].ge(2)
                     & documents[mp.PERSONS_ATTRIBUTED].ge(2)].head(3)
for row in examples.itertuples(index=False):
    names = spans[spans[mp.SCRUBBER].eq(row.scrubber) & spans[mp.BENCHMARK].eq(row.benchmark)
                  & spans[mp.RECORD_ID].eq(row.record_id) & spans[mp.LABEL].eq(persons.NAME_LABEL)]
    print(f'{row.benchmark} #{row.record_id}: {row.persons} persons, lines used {row.lines_used}, shared {row.lines_shared}')
    display(names.sort_values(mp.START)[[mp.PERSON, mp.VALUE, mp.OUTCOME, mp.SURROGATE, mp.LINE, mp.LINE_CATEGORY]])"""),
]


def build():
    cells = []
    for index, (kind, source) in enumerate([('code', MAGIC), *CELLS]):
        cell = dict(cell_type=kind, id=f'multi-{index:02d}', metadata={}, source=source.splitlines(keepends=True))
        if kind == 'code':
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    return dict(cells=cells, metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                                     'language_info': {'name': 'python'}}, nbformat=4, nbformat_minor=5)


def main():
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + '\n')
    print(f'wrote {TARGET}')


if __name__ == '__main__':
    main()
