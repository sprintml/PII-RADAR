"""Build the unified masking coverage notebook."""
from pathlib import Path
import json

TARGET = Path(__file__).resolve().parents[3] / 'notebooks/benchmark_eval.ipynb'
CELLS = [
('markdown', """# Full-population masking coverage evaluation

Score source COPY/EDIT decisions independently of replacement text. PII-RADAR is scored on its source gate at copy threshold 0.7: a source token whose P(copy) lies below the threshold is edited, and that decision is the masking decision, whatever the decoder then writes. Maskers use uniquely verified placeholder reconstruction. Anonymizer uses full replayed operation spans. Other rewrites use gold-blind alignment and word-piece expansion as in `src.detection_bench.commands.mask_rewriter_edits`; evidence labels distinguish verified replay from estimated alignment. Inserted output text has no source position and is dropped. PII-RADAR retains its source-gate masking decision and threshold sweep.

`SHARED_POPULATION` (first code cell) picks the documents scored: `True` (default) scores every system on the documents *all* systems can score (verified or estimated evidence) in a benchmark (`replacement.verified_population`), so a masker whose placeholder replay is ambiguous on a PII-dense document drops that document for every system rather than for itself alone, and the rows compare like with like; `False` scores each system on its own usable documents (the old behaviour) and writes every export with an `_own_evidence` suffix. The coverage frame reports both slices (`population_*` and `unshared_verified_*`).

`KIND_SCOPE` defaults to `claimed`: each scrubber is scored only on the intersection of the project's `PII_KINDS` taxonomy and its supported categories (`claimed_scope(scrubber, PII_KINDS)`). Gold outside the taxonomy or unsupported by that scrubber is ignored for recall and precision. The same restriction applies to the copy-threshold sweep. Taxonomy-only exports carry `_pii_types`; all-category exports carry `_all_types`. Existing annotation cleanup and ignored regions apply under every scope. Gold comes from supplied source annotations; generated replacement profiles are never gold. Address components are used only when supplied by gold. Lexical tokens use the existing ICU word/number tokenizer (208-864 has two tokens). Strict token coverage requires all substantive characters of a gold token; relaxed coverage requires any. Strict span coverage requires every letter, number and combining mark; copied punctuation and whitespace are allowed. Generic words inside a gold span are scored like an ignored region (`generic_tokens.py`): street-type words (the rewriter track's `units.STREET_STOP_TOKENS`: Street, Avenue, Rue, Via, Avenida, ul., ...) and the labels of the other address parts (`Apt`, `Suite`, `n.º`, `CEP`, directions) inside an address, and function words (`the`, `of`, `de`, `la`, `van`, ...; inside a person name only in lower case) inside any span. They are no gold token, strict coverage never requires them, and selecting them is neither a hit nor a false positive; a selected `the` outside gold is still a false positive. Token precision counts selected lexical tokens overlapping gold as hits and selected tokens outside gold and ignored regions as false positives. Span precision counts the gold spans the selection touches as hits and, as false positives, the runs of selected substantive characters outside gold (bridging punctuation and whitespace, never gold) that cover a clean lexical token -- so a selection that spills from a name into the sentence around it pays for the spill, and selecting a whole document is not a perfect span score. Full and partial coverage counts are separate.

Input texts, annotations, ignored regions, languages and duplicate counts must match across systems. Documents without surviving in-scope gold remain in scores: selections outside all gold spans and ignored regions contribute false positives. Macro precision includes all scored documents; macro recall and F1 include only documents with in-scope gold. Micro scores pool counts. Unavailable evidence is excluded from scores and its document and gold coverage is reported explicitly. SPY and Privasis precision uses incomplete gold. Anonymizer and Privasis-cleaner systems are included as maskers; Privasis benchmark datasets remain included. Replacement/disclosure scoring remains a separate policy."""),
('code', """from pathlib import Path
import os
# The paper's detection tables count every gold word.
os.environ['BENCHMARK_EVAL_GENERIC_WORDS'] = 'count'
import pandas as pd
from IPython.display import display
from src.detection_bench.benchmarks import selection, replacement, mask_coverage, population_cache
from src.detection_bench.benchmarks.eval import benchmark_files, is_complete
from src.detection_bench.common.paths import OUTPUTS_DIR, split_scrubbed_stem
from src.detection_bench.common.plot_utils import FANCY_NAMES
from src.detection_bench.commands.eval_selection import evaluate_paths
SCRUBBERS = sorted(s for s in set(FANCY_NAMES) - {'scrubadub', 'presidio'} if mask_coverage.included_system(s))
from src.detection_bench.benchmarks.kind_scope import claimed_scope
from src.detection_bench.benchmarks.labels import PII_KINDS
KIND_SCOPE = 'claimed'  # 'claimed' | 'pii' | 'all': every gold label counts for every system, no kind filter
if KIND_SCOPE not in ('pii', 'claimed', 'all'):
    raise ValueError(f'Unknown KIND_SCOPE {KIND_SCOPE!r}')
SHARED_POPULATION = None
EVAL_KINDS = frozenset(PII_KINDS) if KIND_SCOPE == 'pii' else None
SCOPES = {system: (sorted(claimed_scope(system, PII_KINDS)) if KIND_SCOPE == 'claimed'
                   else sorted(PII_KINDS) if KIND_SCOPE == 'pii' else 'ALL') for system in SCRUBBERS}
print(f'Category scope: {KIND_SCOPE}' + (' (claimed kinds below)' if KIND_SCOPE == 'claimed' else ' (project PII taxonomy)' if KIND_SCOPE == 'pii' else ' (every gold label)'))
display(pd.DataFrame([dict(scrubber=system, kinds=kinds) for system, kinds in SCOPES.items()]))
FORCE = os.environ.get('BENCHMARK_EVAL_FORCE', '0') == '1'
WORKERS = int(os.environ.get('BENCHMARK_EVAL_WORKERS', '64'))"""),
('code', """# Changing the threshold re-scores only the copy-gate (PII-RADAR) runs, and none at all for a threshold of
# mask_coverage_sweep.COPY_THRESHOLD_GRID: every other run's selection, population audit and pooled table row is
# cached per run (selection.evaluate_file, population_audit, population_cache).
RADAR_COPY_THRESHOLD = 0.95
OUT_TAG = {"pii": "_pii_types", "claimed": "", "all": "_all_types"}[KIND_SCOPE] + (
    "" if SHARED_POPULATION else "_own_evidence"
)
OUT_TAG+=f'_{RADAR_COPY_THRESHOLD}'"""),
('code', """print(selection.tokenizer_info())
paths = sorted(p for p in benchmark_files() if split_scrubbed_stem(p)[1] in SCRUBBERS)
complete_paths = [p for p in paths if is_complete(p)]
print("Incomplete runs:", [str(p) for p in paths if p not in complete_paths])"""),
('code', """from src.detection_bench.benchmarks.population_audit import audit_runs

population_audit = audit_runs(
    paths,
    SCRUBBERS,
    output=OUTPUTS_DIR
    / f"_{RADAR_COPY_THRESHOLD}_benchmark_masking_population_errors.json",
)
display(pd.DataFrame(population_audit["runs"]))"""),
('code', """results = evaluate_paths(
    complete_paths,
    workers=WORKERS,
    mode="selection",
    copy_threshold=RADAR_COPY_THRESHOLD,
    force=FORCE,
    supported_types_only=KIND_SCOPE == "claimed",
    kinds=EVAL_KINDS,
    scoring_policy="mask_coverage",
)
if not results:
    raise RuntimeError("No complete runs")"""),
('markdown', """## Selection evidence and gold coverage
Scores use reconstructed source masks or verified selection evidence. Rewriter evidence labels identify estimated alignment; these estimates are usable masking decisions, not proof of semantic privacy. Coverage includes all input documents and all surviving gold, including unavailable selections."""),
('code', """coverage = pd.DataFrame([dict(benchmark=r['benchmark'], scrubber=r['scrubber'],
    records=r['records'], evidence=r['evidence'], failures=r['failures']) for r in results])
display(coverage)
POPULATION = replacement.verified_population(results, SCRUBBERS, include_estimated=True) if SHARED_POPULATION else None
shared, diagnostics = population_cache.full_population(
    results, SCRUBBERS, scope_policy='per_scrubber' if KIND_SCOPE == 'claimed' else 'common', population=POPULATION,
    include_estimated=True, workers=WORKERS)
expected = {'nemotron_test': 100000, 'pii_masking_300k_validation': 47728, 'privasis_zero_hard': 1149,
            'privasis_zero_vanilla': 1042, 'redact_full': 13427, 'spy_legal': 4197, 'spy_medical': 4491}
for benchmark, count in expected.items():
    assert shared.loc[shared.benchmark.eq(benchmark), 'documents'].eq(count).all(), benchmark
if SHARED_POPULATION:
    print('Shared population (documents every system can score):')
    display(pd.DataFrame([dict(benchmark=b, input_documents=expected.get(b), shared_documents=len(keys),
                               shared_share=len(keys) / expected[b] if b in expected else float('nan'))
                          for b, keys in POPULATION.items()]).round(3))
# with pd.option_context('display.max_rows', None, 'display.max_colwidth', None):
#     display(diagnostics)
#     display(shared.round(3))
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
coverage.to_csv(OUTPUTS_DIR / f'benchmark_masking_evidence{OUT_TAG}.csv', index=False)
diagnostics.to_csv(OUTPUTS_DIR / f'benchmark_masking_coverage{OUT_TAG}.csv', index=False)
shared.to_csv(OUTPUTS_DIR / f'benchmark_masking_metrics{OUT_TAG}.csv', index=False)"""),
('markdown', """## Masking tables
One micro table per level (`outputs/detection_bench/benchmark_masking_token.tex`, `outputs/detection_bench/benchmark_masking_span.tex`; `_all_types` suffix under `KIND_SCOPE = 'all'`): the benchmarks are column groups over **Precision**, **Recall** and **F1**, the systems are the rows, and the best value of a column is bold with the runner-up underlined. The last group, **Micro avg (complete gold)**, sums the selection and gold counts of the complete-gold benchmarks (Nemotron, 300k, REDACT) before taking the rates -- SPY and Privasis stay out of it, so its precision and F1 are sound and printed in black; a system missing one of the three has no total and shows `--`. Only SPY and Privasis precision and F1 are greyed; recall stays in normal text. Three additional tables show **Precision**, **Recall**, and **F1** separately (`outputs/detection_bench/benchmark_masking_precision.tex`, `*_recall.tex`, `*_f1.tex`, with the active export suffix). Each benchmark has **Span level / Token level** columns; scrubbers are rows. Span precision counts selected source runs overlapping gold as hits; runs bridge punctuation and whitespace, but never copied substantive characters. Set `COVERAGE_MODE` to `strict` (default) or `overlap` in the table cell; it controls both recalls and the recall used in F1. Coverage denominators are exported alongside the tables."""),
('code', """COVERAGE_MODE = 'strict'  # 'strict' or 'overlap'
tables = mask_coverage.tables(shared, SCRUBBERS, mode=COVERAGE_MODE,
                              label='tab:benchmark-masking' + OUT_TAG.replace('_', '-'))

print(tables["recall"])
print(tables["precision"])
print(tables["f1"])"""),
]


# Appended to the masking notebook after the masking tables, so the ids of the `CELLS` never move.
SWEEP_CELLS = [
('markdown', """## PII-RADAR copy-threshold sweep
Every PII-RADAR system in the tables (`selection.uses_copy_gate`: PII-RADAR and the two benchmaxx runs) is swept on its own.
Its source gate stores P(copy) for every source token, and the tables above count a token as selected when its
P(copy) lies below `RADAR_COPY_THRESHOLD`. This section re-reads the stored gate at every threshold of
`mask_coverage_sweep.COPY_THRESHOLD_GRID` (printed below; it must hold `RADAR_COPY_THRESHOLD`) on the same documents
under the same `KIND_SCOPE`, `COVERAGE_MODE` and `SHARED_POPULATION`: only the threshold moves, and nothing is decoded
again, since the gate alone is the masking evidence. A higher threshold selects a superset of the tokens, so recall
never falls; precision usually does. The slice at `RADAR_COPY_THRESHOLD` must reproduce the system's per-benchmark
cells above (`check_against`). **Tables** (`outputs/detection_bench/benchmark_masking_copy_threshold_{token,span}.tex`): one per level, a
row per benchmark and metric and a column per threshold; the best value of a row is bold and the runner-up
underlined, the last group is the tables' *Micro avg (complete gold)*, and grey SPY and Privasis precision and F1 use
incomplete gold. **Figures** (PDF and PNG in `outputs/detection_bench/benchmark_masking_copy_threshold/`): one per benchmark plus one for
the complete-gold micro average, token level left and span level right, with precision, recall and F1 over the
thresholds and a dotted line at `RADAR_COPY_THRESHOLD`; the y axis of a figure is zoomed on its own scores (shared by
both panels), so read values across benchmarks off the tables. The long frame is
`outputs/detection_bench/benchmark_masking_copy_threshold.csv`. PII-RADAR (`pii_radar`) keeps these names; any other swept system
adds its tag (`benchmark_masking_copy_threshold_radar_benchmaxx...`), and every export carries the notebook's
`OUT_TAG`. The first run scores the files at the grid's other thresholds; later runs load the caches."""),
('code', """from src.detection_bench.benchmarks import mask_coverage_sweep
print('Copy thresholds:', ', '.join(f'{t:g}' for t in mask_coverage_sweep.COPY_THRESHOLD_GRID))
# Every included system with a copy gate is swept on its own; PII-RADAR keeps the plain export names.
SWEEP_REFERENCE = 'pii_radar'
SWEPT = sorted((s for s in SCRUBBERS if selection.uses_copy_gate(s)), key=lambda s: s != SWEEP_REFERENCE)
sweep_stems = {s: 'benchmark_masking_copy_threshold' + ('' if s == SWEEP_REFERENCE else f'_{s}') for s in SWEPT}
threshold_sweeps = {}
for RADAR in SWEPT:
    radar_paths = [p for p in complete_paths if split_scrubbed_stem(p)[1] == RADAR]
    threshold_results = mask_coverage_sweep.evaluate_grid(radar_paths, mask_coverage_sweep.COPY_THRESHOLD_GRID,
                                                          workers=WORKERS, force=FORCE,
                                                          supported_types_only=KIND_SCOPE == 'claimed', kinds=EVAL_KINDS)
    threshold_sweep = mask_coverage_sweep.sweep_frame(
        threshold_results, RADAR, mode=COVERAGE_MODE, scope_policy='per_scrubber' if KIND_SCOPE == 'claimed' else 'common',
        population=POPULATION, workers=WORKERS)
    mask_coverage_sweep.check_against(threshold_sweep, shared, copy_threshold=RADAR_COPY_THRESHOLD, mode=COVERAGE_MODE)
    threshold_sweeps[RADAR] = threshold_sweep
    stem = sweep_stems[RADAR]
    threshold_sweep.to_csv(OUTPUTS_DIR / f'{stem}{OUT_TAG}.csv', index=False)
    threshold_tables = mask_coverage_sweep.tables(
        threshold_sweep, label=f"tab:{stem.replace('_', '-')}" + OUT_TAG.replace('_', '-'),
        marked_threshold=RADAR_COPY_THRESHOLD)
    for level, table in threshold_tables.items():
        with pd.option_context('display.width', 250):
            display(mask_coverage_sweep.pivot(threshold_sweep, level).round(3))
        (OUTPUTS_DIR / f'{stem}_{level}{OUT_TAG}.tex').write_text(table + '\\n', encoding='utf-8')
        print(table)"""),
('code', """import matplotlib.pyplot as plt
from src.detection_bench.common.plot_utils import setup_matplotlib
setup_matplotlib()
plt.rcParams['figure.dpi'] = 100
for RADAR, threshold_sweep in threshold_sweeps.items():
    print(FANCY_NAMES.get(RADAR, RADAR))
    threshold_figures = mask_coverage_sweep.figures(threshold_sweep, marked_threshold=RADAR_COPY_THRESHOLD)
    written = mask_coverage_sweep.write_figures(threshold_figures, OUTPUTS_DIR / f'{sweep_stems[RADAR]}{OUT_TAG}')
    print('\\n'.join(str(path) for path in written))
    for figure in threshold_figures.values():
        display(figure)
        plt.close(figure)"""),
('markdown', """## Per-PII-type coverage of the PII-RADAR variants
The masking tables pool every gold span of a benchmark into one recall. This section splits it by gold kind for every
PII-RADAR variant in the tables (the copy-gate systems: PII-RADAR and the two benchmaxx runs), on the same selection --
each variant's gate at `RADAR_COPY_THRESHOLD` -- and under the same `KIND_SCOPE` (`all`: every gold label is a kind of
its own). `src/detection_bench/benchmarks/mask_coverage_kinds.py` replays `mask_coverage.record_counts` with the labels kept, so the
units are the tables' units: a gold span (or a lexical gold token) is covered strictly when every substantive
character of it is selected, and generic words and ignored regions are set aside as in the tables. The first table
below checks that the pooled per-kind counts give back the tables' span recall. Precision has no per-kind split: the
gate names no kind, so a selection outside gold belongs to none. A gold interval with two labels counts under each.

Counts are pooled over the seven benchmarks (micro). The tables and the figure keep the kinds with at least
`mask_coverage_kinds.MIN_GOLD` gold spans, most frequent first; the second table is each benchmaxx run minus
PII-RADAR. The figure (`mask_coverage_kinds_figure.recall_figure`) draws the strict span recall, one bar per variant,
with the kinds in three groups: the 21 profile fields every variant edits (PII-RADAR's schema, `scope.RADAR_KINDS`),
the other identifiers, and every other kind (dates, organisations, quasi-identifiers, special categories, free text).
The benchmaxx runs also edit username, URL, employer, occupation, generic id and IBAN, so those kinds sit outside the
first group although the two runs were trained on them. Token recall is in the LaTeX table. Exports in
`outputs/detection_bench/benchmark_masking_kinds{OUT_TAG}/`: `kinds_by_benchmark.csv` (every kind and benchmark), `kinds_pooled.csv`,
`kinds_recall.tex` (`tab:benchmark-masking-kinds...`) and the bar chart `kinds_recall.{pdf,png}`."""),
('code', """from src.detection_bench.benchmarks import mask_coverage_kinds, radar_conditioning
from src.detection_bench.common.plot_utils import COLOR_BY_SCRUBBER
from src.detection_bench.benchmarks.kind_scope import claimed_scope
RADAR_REFERENCE = 'pii_radar'
# Every included PII-RADAR variant (copy-gate system), PII-RADAR first.
RADAR_VARIANTS = sorted((s for s in SCRUBBERS if selection.uses_copy_gate(s)), key=lambda s: s != RADAR_REFERENCE)
RADAR_NAMES = {**FANCY_NAMES, RADAR_REFERENCE: 'PII-RADAR (ours)'}
KINDS_OUT = OUTPUTS_DIR / f'benchmark_masking_kinds{OUT_TAG}'
KINDS_OUT.mkdir(parents=True, exist_ok=True)
kinds_by_scrubber = {s: claimed_scope(s, PII_KINDS) if KIND_SCOPE == 'claimed' else EVAL_KINDS for s in RADAR_VARIANTS}
kind_results = mask_coverage_kinds.evaluate_many(
    [p for p in complete_paths if split_scrubbed_stem(p)[1] in RADAR_VARIANTS], workers=WORKERS,
    copy_threshold=RADAR_COPY_THRESHOLD, kinds_by_scrubber=kinds_by_scrubber, force=FORCE)
kinds_by_benchmark = mask_coverage_kinds.kind_frame(kind_results)
kinds_pooled = mask_coverage_kinds.pooled_frame(kinds_by_benchmark)
kinds_by_benchmark.to_csv(KINDS_OUT / 'kinds_by_benchmark.csv', index=False)
kinds_pooled.to_csv(KINDS_OUT / 'kinds_pooled.csv', index=False)
# The per-kind counts must give back the tables' pooled span recall (a doubly labelled interval adds to `kind_gold`).
table_counts = shared[shared.scrubber.isin(RADAR_VARIANTS)].groupby('scrubber')[['span_full', 'gold_span']].sum()
kind_counts = kinds_by_benchmark[kinds_by_benchmark.level.eq('span')].groupby('scrubber')[['full', 'gold']].sum()
display(pd.DataFrame({'table_span_recall': table_counts.span_full / table_counts.gold_span,
                      'kind_span_recall': kind_counts.full / kind_counts.gold,
                      'gold_span': table_counts.gold_span, 'kind_gold': kind_counts.gold}).reindex(RADAR_VARIANTS).round(4))
span_table = mask_coverage_kinds.recall_table(kinds_pooled, RADAR_VARIANTS, level='span')
# The token panel follows the span panel's kinds and order.
kind_tables = {'span': span_table, 'token': mask_coverage_kinds.recall_table(
    kinds_pooled, RADAR_VARIANTS, level='token', min_gold=0).reindex(span_table.index)}
with pd.option_context('display.max_rows', 200, 'display.width', 250):
    display(kind_tables['span'].rename(columns=RADAR_NAMES).round(3))
    display(mask_coverage_kinds.delta_table(kind_tables['span'], RADAR_REFERENCE).rename(columns=RADAR_NAMES).round(3))"""),
('code', """from src.detection_bench.benchmarks import mask_coverage_kinds_figure
from src.detection_bench.common.plot_utils import COLORS_LIST
kind_figure = mask_coverage_kinds_figure.recall_figure(
    kind_tables["span"],
    RADAR_VARIANTS,
    names=RADAR_NAMES,
    colors=dict(zip(RADAR_VARIANTS, COLORS_LIST)),
    kind_names=radar_conditioning.KIND_NAMES,
    title=f"Per-kind recall",
)
print('\\n'.join(str(path) for path in mask_coverage_sweep.write_figures({'kinds_recall': kind_figure}, KINDS_OUT)))
display(kind_figure)
plt.close(kind_figure)
kinds_tex = mask_coverage_kinds.latex_recall_table(
    kind_tables, RADAR_VARIANTS, names=RADAR_NAMES, kind_names=radar_conditioning.KIND_NAMES,
    caption=(f'Strict recall per gold kind of the PII-RADAR variants at copy threshold {RADAR_COPY_THRESHOLD:g}, pooled '
             f'over the seven benchmarks: kinds with at least {mask_coverage_kinds.MIN_GOLD} gold spans, most frequent '
             'first. The best recall of a row and level is bold.'),
    label='tab:benchmark-masking-kinds' + OUT_TAG.replace('_', '-'))
(KINDS_OUT / 'kinds_recall.tex').write_text(kinds_tex + '\\n', encoding='utf-8')
print(kinds_tex)"""),
# The executed notebook's trailing sort-by-one-system display cell is not generated: its column label no longer exists.
('markdown', """## Cost frontier
What each system's recall costs. One figure per quality metric -- span and token level, recall and F1 -- each a
single panel: x is the pooled throughput of `src/detection_bench/scrub_cost/pooling.py` (one process per A40 over the same seven
benchmarks, a card shared by concurrent processes counted once), y is the metric read from the masking tables' own
frame (`shared` above, so the same evidence, `KIND_SCOPE`, `SHARED_POPULATION` and `COVERAGE_MODE`), and the
systems are named in the legend. Quality is **micro over the complete-gold benchmarks** (Nemotron, 300k, REDACT) --
counts summed, the rate taken once, exactly the tables' *Micro avg (complete gold)* column and the `complete_gold`
row of the sweep above. A timed system absent from the masking tables is dropped with a printed complaint rather than scored by another rule. SPY and Privasis are out for the reason they are blanked there: one annotated
person per document makes the rest of the PII a false positive, so their precision measures the annotation, not
the system. As in the teaser, the staircase is
the Pareto frontier on (speed, metric) of the prior methods alone, the region it dominates shaded, and PII-RADAR is the
red star: above or right of the shading it does what no prior method does. Precision is
reported in the points frame below rather than drawn: the F1 figures are what say whether a recall was bought by
over-masking.

Every system is read at the best implementation it has: the generative baselines on vLLM, PII-RADAR still on the
transformers path, and Presidio / Piiranha / OPF with no generation loop for a backend to change. PII-RADAR's point
is the conservative one -- a vLLM implementation could only move it right, and nothing it already dominates would
move at all.

The copy threshold is not an axis here: it costs nothing at scrub time, so the sweep would stack on one vertical
line -- that ablation is the section above. Prerequisite: `src.detection_bench.commands.scrub_cost_report` for the timings. Figures and
frames in `outputs/detection_bench/cost_frontier/` (`_all_types` / `_own_evidence` suffixes as above), rules in
`src/detection_bench/benchmarks/cost_frontier.py`."""),
('code', """from src.detection_bench.benchmarks import cost_frontier
frontier = cost_frontier.build(
    scored=cost_frontier.quality(shared, mode=COVERAGE_MODE),
    names={**cost_frontier.DISPLAY_NAMES, 'pii_radar': 'PII-RADAR (ours)'},
)
for complaint in frontier.dropped:
    print('drop', complaint)
print('\\n'.join(str(path) for path in cost_frontier.write(frontier, OUTPUTS_DIR / f'cost_frontier{OUT_TAG}')))
display(frontier.points.round(3))
for metric in cost_frontier.METRICS:
    figure = frontier.figures[metric.key]
    display(figure)
    plt.close(figure) """),
]


# Appended after the sweep and cost-frontier cells under their own `persons-*` ids. The section reads only the gold,
# so `sync_cells('persons-')` can write it into an executed notebook without the cells above it.
PERSON_CELLS = [
('markdown', """## Persons per document in the gold
PII-RADAR rewrites a document from **one** profile -- one per piece of up to 8,192 tokens, one value per field -- and its
training folds every person of a template onto that profile, so all the people a document names are rewritten to one
identity. How many people do the benchmarks' documents hold, how serious is the many-person case, and how many
profiles per document (K) would cover them? Counted from the gold spans alone: the eval's re-anchored gold
(`gold_anchor.anchor_record_spans`), no scrubber output, one row per record as PII-RADAR scrubs it (pii-masking-300k
fragments count separately). Rules in `src/detection_bench/benchmarks/persons.py`.

- **Persons (names)**: the gold `PERSON_NAME` mentions grouped into the fewest people the gold allows.
  Whitespace-adjacent parts of different slots fuse into one name (Nemotron `first_name` + `last_name`); a mention
  whose name tokens all occur in another is that person (`Mr. Smith` in `John Smith`; by substring in CJK, Hangul and
  Thai); every remaining whole name is a person, and the remaining single parts pair up across slots -- a given name
  and a surname in separate fields can be one person, two given names in one slot cannot. Titles, particles, pronouns
  and initials are no name tokens. A URL, a value whose head (before a comma or bracket) still holds an `@` or a digit,
  a phrase (`maternal aunt`; `my husband, Marek Kowalski` keeps `Marek Kowalski`), and a Privasis key naming an
  organisation or an event (`initiative_name`, `facility_2_name`) hold no name. Transliterations, inflected surnames
  and handles are not merged, so such a document reads one person too many; names Privasis files under OTHER_PROFILE /
  OTHER_EVENT are not read.
- **Profiles needed**: the larger of the persons and the most distinct values of one identity kind (e-mail, username,
  phone, DOB, card, SSN, national / tax ID, passport, driver licence, IP -- both versions fill the profile's one
  field), compared in `radar_conditioning.canonical` form, a value inside a longer one of its kind being that value.
  It is the K a set of one-value-per-field profiles needs so that no two distinct gold values share a surrogate; a
  person with a work and a private e-mail needs two as well. A birthdate must be a calendar day from 1900 to the
  reference date, an e-mail personal (not `hr-team@`), a username one word. Address, city, postcode, country, age and
  sex are left out: people share them, or they identify nobody (the field-by-field view below counts them).
- **Collapsed at K**: the share of the distinct gold identities -- the persons, plus every identity kind's values for
  *profiles needed* -- that K profiles must fold onto an already-used value, sum(max(n - K, 0)) / sum(n).

Shares are over the documents whose gold annotates anyone (*with gold*); K50 ... K99 are the smallest K covering that
share of them. † marks the single-person-gold benchmarks (`SINGLE_PERSON_BENCHMARKS`): SPY annotates only its Faker
persona and Privasis-Zero mostly its subject, so their counts are floors. Tables (CSV) and figures (PDF, PNG) in
`outputs/detection_bench/benchmark_persons/`; the per-document counts are cached under `data/detection_bench/eval/benchmarks/persons/`."""),
('code', """from pathlib import Path
import os
import pandas as pd
from IPython.display import display
from src.detection_bench.benchmarks import persons
from src.detection_bench.common.paths import OUTPUTS_DIR
PERSONS_OUT = OUTPUTS_DIR / 'benchmark_persons'
PERSONS_OUT.mkdir(parents=True, exist_ok=True)
person_frame = persons.load_frames(workers=int(os.environ.get('BENCHMARK_EVAL_WORKERS', '4')))
person_summary = persons.summary(person_frame)
person_kinds = persons.kind_frame(person_frame)
person_coverage = persons.coverage(person_frame)
for name, table in {'summary': person_summary, 'kinds': person_kinds, 'coverage': person_coverage}.items():
    table.to_csv(PERSONS_OUT / f'{name}.csv', index=False)
print(f'{len(person_frame):,} documents; {person_frame.non_name_spans.sum():,} of '
      f'{person_frame.name_spans.sum():,} PERSON_NAME spans hold no name')
with pd.option_context('display.max_rows', None, 'display.max_columns', None, 'display.width', 250):
    display(persons.summary_table(person_summary))
    print('Documents holding the kind with two or more distinct values (%):')
    display(persons.kind_table(person_kinds, 'multi_share'))
    print('Documents needing two or more profiles in which the kind reaches that count (%):')
    display(persons.kind_table(person_kinds, 'sets_profiles'))"""),
('code', """# Documents with two or more persons, spread over each file, to read the grouping against the text.
for benchmark in persons.BENCHMARK_ORDER:
    print('\\n'.join(persons.examples(person_frame, benchmark, count=3)))"""),
('code', """import matplotlib.pyplot as plt
from src.detection_bench.benchmarks import mask_coverage_sweep
from src.detection_bench.common.plot_utils import setup_matplotlib
setup_matplotlib()
plt.rcParams['figure.dpi'] = 100
person_figures = {'persons_per_document': persons.distribution_figure(person_frame),
                  'profiles_coverage': persons.coverage_figure(person_coverage)}
print('\\n'.join(str(path) for path in mask_coverage_sweep.write_figures(person_figures, PERSONS_OUT)))
for figure in person_figures.values():
    display(figure)
    plt.close(figure)"""),
('markdown', """### Field by field: do the extra profiles need every field?
*Profiles needed* gives every extra profile all its fields, but a second person may appear by name alone. Here every
profile field the gold annotates is counted the same way, one distinct-value count per document and field, with the
quasi-identifiers and the address included (`persons.FIELD_GROUPS`, `OTHER_FIELDS`):

- **Field groups**, from the name outwards:
  - *Names, sex*: the persons as above, and the sex, which goes with a given name.
  - *+ e-mail, username*: both are built from the name.
  - *+ phone, birth date, IDs*: phone, birth date, age, card, SSN, national / tax ID, passport, driver licence, IP.
  - *+ address*: street address, city, postcode, country.
- **Folding of the added fields**:
  - A sex folds to male / female / other / undisclosed, from 300k's abbreviations (`h`, `v`, `w`, `a`) and REDACT's
    25 languages; any other value under a sex key (a name, an ID) is dropped.
  - An age is a single number from 1 to 120, and a postcode must hold a digit.
  - A country code (up to three letters) counts once with a spelled-out country whose letters it picks out in order
    (`CH` / Schweiz, `ES` / España) or with a longer code (`US` / `USA`); GB and UK map onto the United Kingdom.
  - Not counted: 300k's unit designators (`SECADDRESS`, `Apt 42`); the states, counties and free locations filed
    under CITY; and the state itself (Nemotron writes one as `TX` and `Texas`).
- **What the extra profiles need**: the last group holding a field with two or more distinct values; *none* means
  one profile holds the document.
- **Designs**: the first one, two, three or four groups get K values (K per-person profiles carrying those fields)
  and every other field one shared value. A design covers a document when no field outside its groups repeats and
  no field inside them holds more than K values. *+ address* gives every field K values, i.e. K whole profiles;
  per-field lists capped at K cover the same documents and only lose the link between a person's name and e-mail.

Shares are over the documents whose gold holds any profile field."""),
('code', """person_fields = persons.field_frame(person_frame)
person_designs = persons.design_coverage(person_frame)
person_needs = persons.needs_shares(person_frame)
for name, table in {'fields': person_fields, 'designs': person_designs}.items():
    table.to_csv(PERSONS_OUT / f'{name}.csv', index=False)
person_needs.rename_axis(persons.BENCHMARK).to_csv(PERSONS_OUT / 'needs.csv')
with pd.option_context('display.max_rows', None, 'display.max_columns', None, 'display.width', 250):
    print('Documents holding the field with two or more distinct values (%):')
    display(persons.field_table(person_fields, 'multi_share'))
    print('Smallest K covering 95 % of the documents holding the field:')
    display(persons.field_table(person_fields, 'k95', percent=False))
    print('Of the documents naming two or more persons that hold the field, holding two or more of it (%):')
    display(persons.field_table(person_fields, 'with_persons'))
    print('What the extra profiles need (% of the documents with any profile field):')
    display((100 * person_needs.rename(index=persons.head)).round(1))
    print('Documents covered (%) when only the first field groups get K values:')
    display(persons.design_table(person_designs, ks=(1, 2, 3, 4, 5, 6, 8, 10)))"""),
('code', """field_figures = {'fields_needed': persons.needs_figure(person_frame),
                 'designs_coverage': persons.design_figure(person_designs)}
print('\\n'.join(str(path) for path in mask_coverage_sweep.write_figures(field_figures, PERSONS_OUT)))
for figure in field_figures.values():
    display(figure)
    plt.close(figure)"""),
]


MAGIC = """%cd ..
%load_ext autoreload
%autoreload 2
"""



KIND_SCOPE_SWITCH = "KIND_SCOPE = 'claimed'"


def build(kind_scope='claimed'):
    """The unified masking notebook; supported categories within the project PII taxonomy by default."""
    if kind_scope not in ('pii', 'claimed', 'all'):
        raise ValueError(f'Unknown kind scope {kind_scope!r}')
    cells = []
    selected = [('code', MAGIC), *CELLS, *SWEEP_CELLS]
    if kind_scope != 'claimed':
        assert sum(source.count(KIND_SCOPE_SWITCH) for _, source in selected) == 1
        selected = [(kind, source.replace(KIND_SCOPE_SWITCH, f"KIND_SCOPE = '{kind_scope}'")) for kind, source in selected]
    numbered = [(f'masking-{i:02d}', kind, source) for i, (kind, source) in enumerate(selected)]
    numbered += [(f'persons-{i:02d}', kind, source) for i, (kind, source) in enumerate(PERSON_CELLS)]
    for cell_id, kind, source in numbered:
        cell = dict(cell_type=kind, id=cell_id, metadata={}, source=source.splitlines(keepends=True))
        if kind == 'code':
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    return dict(cells=cells, metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                                     'language_info': {'name': 'python'}}, nbformat=4, nbformat_minor=5)


def main():
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + '\n')
    print(f'wrote {TARGET}')


def sync_cells(prefix, target=TARGET):
    """Write the built cells whose id starts with `prefix` into the notebook on disk; every other cell keeps its
    source and outputs.

    The executed notebook carries hand edits the builder does not, which `main()` would overwrite. A cell already in
    the notebook is replaced in place (its outputs dropped), a new one appended. Returns the ids written.
    """
    import nbformat

    fresh = [nbformat.from_dict(cell) for cell in build()['cells'] if cell['id'].startswith(prefix)]
    if not fresh:
        raise ValueError(f'No built cell id starts with {prefix!r}')
    notebook = nbformat.read(target, as_version=4)
    index_by_id = {cell.get('id'): index for index, cell in enumerate(notebook.cells)}
    for cell in fresh:
        if cell['id'] in index_by_id:
            notebook.cells[index_by_id[cell['id']]] = cell
        else:
            notebook.cells.append(cell)
    nbformat.write(notebook, target)
    return [cell['id'] for cell in fresh]



if __name__ == '__main__':
    main()
