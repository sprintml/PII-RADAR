"""Build `notebooks/benchmark_eval_ablations.ipynb`: the masking-coverage evaluation over the 17 PII-RADAR ablations.

    uv run python -m src.detection_bench.commands._build_benchmark_eval_ablations_nb   # tables at threshold 0.95 (the paper's)
    uv run python -m src.detection_bench.commands._build_benchmark_eval_ablations_nb --force   # replace an executed notebook
    uv run python -m src.detection_bench.commands._build_benchmark_eval_ablations_nb --copy-threshold 0.9   # tables at threshold 0.9

The cells follow the working copy of `notebooks/benchmark_eval.ipynb` as its checkpoint twin
`notebooks/benchmark_eval_radar.ipynb` adapted it (explicit system list, `OUT_TAG` prefix, a copy-threshold sweep of
every gated system), with one section per ablated parameter (`src/detection_bench/benchmarks/radar_ablations.py`: the parameter's
ablations as bars against PII-RADAR's lines) in place of the training curve.
Only this notebook is written -- never `benchmark_eval.ipynb`, whose own builder has drifted from it -- and an executed
notebook is only replaced with `--force`, so its outputs never vanish by accident. A copy threshold other than 0.9
gets its own notebook (`benchmark_eval_ablations_0.95.ipynb` for 0.95), so the two runs never overwrite each other.
Execute it on slurm:

    NOTEBOOK=notebooks/benchmark_eval_ablations.ipynb BENCHMARK_EVAL_WORKERS=24 \
        sbatch -c 24 --mem=128G bash_scripts/detection_bench/run_benchmark_eval_nb.sbatch
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Final

import typer

from src.detection_bench.benchmarks import radar_ablations

TARGET: Final = Path("notebooks/benchmark_eval_ablations.ipynb")
# Any other copy threshold is written to its own notebook (`target_for`), so a run at one threshold never overwrites
# the executed notebook of another.
DEFAULT_COPY_THRESHOLD: Final = 0.9
# The paper's ablation tables are read at the main masking notebook's threshold, so a plain run builds
# `benchmark_eval_ablations_0.95.ipynb`; `--copy-threshold 0.9` builds the unsuffixed notebook.
PAPER_COPY_THRESHOLD: Final = 0.95
# The one cell `build` fills in, with the copy threshold.
THRESHOLD_CELL: Final = "abl-03"
CODE: Final = "code"
MARKDOWN: Final = "markdown"

MAGIC: Final = """%cd ..
%load_ext autoreload
%autoreload 2
"""

INTRO: Final = """# PII-RADAR ablations: masking coverage at step 7810

The masking-coverage evaluation of `benchmark_eval.ipynb`, run across the 17 ablations of PII-RADAR's training recipe
instead of across systems. They were exported on 10-09 (30 and 100 frames per token on 11-08 and 11-09) as PII-RADAR
revisions `abl_<variant>` of that recipe (final_radar), and every run stopped at step 7810 of its schedule with the LR
schedule kept: the ablations compare with one another and with PII-RADAR's recipe at the same step, not with a finished
run. Each scrubbed the seven benchmarks under its own tag `radar_abl_<variant>` (`bash_scripts/detection_bench/run_radar_ablations.sbatch`,
for 30 and 100 frames `bash_scripts/detection_bench/run_radar_revision_items.sbatch`: unsharded, seed 0, decoded at the export's copy
threshold 0.5), so every profile-conditioned ablation sees a document with the same sampled identity.

- **Architecture**: causal instead of bidirectional attention; the Qwen3-4B backbone instead of Qwen3-0.6B; no profile
  (the model reads the document alone).
- **Objective**: each span's frames trained by cross-entropy and read left to right up to a PAD, instead of CTC; 3, 5,
  30 or 100 frames per source token instead of 10 (3 and 5 on data rebuilt for their frame count, 30 and 100 on
  PII-RADAR's own data).
- **Loss weights**: copy / edit loss weights other than PII-RADAR's 0.1 / 2 -- the copy weight kept at 0.1 with edit
  weights 0.1, 0.5, 5 and 10, and equal weights from 0.1 to 10.

The references (`REFERENCE_SYSTEMS`) are PII-RADAR runs, drawn as lines in every figure. **PII-RADAR (step 7810)**
(`radar_ckpts_7810`) is the un-ablated recipe at the ablations' step, from its seed-33243 rerun (no un-ablated run of
the ablations' own seed was saved at step 7810): the comparison every ablation is read against, a solid line. The same
rerun's checkpoints 7029 and 8591, one save interval either side, show how far the recipe alone moves between
neighbouring checkpoints; the figures shade the range of the three as a grey band, a crude noise band rather than a
confidence interval. **PII-RADAR (ours)** (`pii_radar`) is the paper's model, the recipe trained to the end
(20,086 steps), a dashed line.

This evaluation reads PII-RADAR's **source gate**, the tokens it decides to edit; what the decoder writes into them is not
scored here. The objective ablations change the writer, so they show here only through the gate trained beside it.

- **Masking tables** at `RADAR_COPY_THRESHOLD`: a row per system, the ablations in parameter order, then PII-RADAR.
- **Copy-threshold sweep**: every system's stored gate re-read over the threshold grid.
- **Overview at the table threshold**: complete-gold micro precision, recall and F1 with each one's difference to
  PII-RADAR (step 7810), recall per benchmark, each system's best threshold and its recall at PII-RADAR (step 7810)'s
  precision.
- **All ablations**: one figure with every ablation's precision, recall and F1 as horizontal bars, so the parameters
  can be compared on one scale.
- **One section per ablated parameter**: attention, backbone, profile conditioning, span objective, frames per token,
  the edit loss weight at copy 0.1, and copy = edit loss weight. Each draws the parameter's ablations as bars against
  PII-RADAR's lines, then their precision-recall paths over the threshold grid.

Every export carries `_radar_abl` in its name (`OUT_TAG`): the tables sit in `outputs/detection_bench/radar_ablations/`, the all-ablations
figure beside them, and the per-parameter figures in `outputs/detection_bench/radar_ablations/by_parameter/`, so the main notebook's files
are never overwritten; no `.tex` file is written. The cost frontier and the persons-per-document sections of the main
notebook are left out: neither depends on the ablation.

### Scoring (as in `benchmark_eval.ipynb`)

Score source COPY/EDIT decisions independently of replacement text. PII-RADAR is scored on its source gate at `RADAR_COPY_THRESHOLD`: a source token whose P(copy) lies below the threshold is edited, and that decision is the masking decision, whatever the decoder then writes. Maskers use uniquely verified placeholder reconstruction. Anonymizer uses full replayed operation spans. Other rewrites use gold-blind alignment and word-piece expansion as in `src.detection_bench.commands.mask_rewriter_edits`; evidence labels distinguish verified replay from estimated alignment. Inserted output text has no source position and is dropped. PII-RADAR retains its source-gate masking decision and threshold sweep.

`SHARED_POPULATION` (first code cell) picks the documents scored: `True` scores every system on the documents *all* systems can score (verified or estimated evidence) in a benchmark (`replacement.verified_population`), so a masker whose placeholder replay is ambiguous on a PII-dense document drops that document for every system rather than for itself alone, and the rows compare like with like; `None` / `False` (as here and in the main notebook) scores each system on its own usable documents and writes every export with an `_own_evidence` suffix. The coverage frame reports both slices (`population_*` and `unshared_verified_*`).

`KIND_SCOPE` defaults to `claimed`: each scrubber is scored only on the intersection of the project's `PII_KINDS` taxonomy and its supported categories (`claimed_scope(scrubber, PII_KINDS)`). Gold outside the taxonomy or unsupported by that scrubber is ignored for recall and precision. The same restriction applies to the copy-threshold sweep. Taxonomy-only exports carry `_pii_types`; all-category exports carry `_all_types`. Existing annotation cleanup and ignored regions apply under every scope. Gold comes from supplied source annotations; generated replacement profiles are never gold. Address components are used only when supplied by gold. Lexical tokens use the existing ICU word/number tokenizer (208-864 has two tokens). Strict token coverage requires all substantive characters of a gold token; relaxed coverage requires any. Strict span coverage requires every letter, number and combining mark; copied punctuation and whitespace are allowed. Generic words inside a gold span are scored like an ignored region (`generic_tokens.py`): street-type words (the rewriter track's `units.STREET_STOP_TOKENS`: Street, Avenue, Rue, Via, Avenida, ul., ...) and the labels of the other address parts (`Apt`, `Suite`, `n.º`, `CEP`, directions) inside an address, and function words (`the`, `of`, `de`, `la`, `van`, ...; inside a person name only in lower case) inside any span. They are no gold token, strict coverage never requires them, and selecting them is neither a hit nor a false positive; a selected `the` outside gold is still a false positive. Token precision counts selected lexical tokens overlapping gold as hits and selected tokens outside gold and ignored regions as false positives. Span precision counts the gold spans the selection touches as hits and, as false positives, the runs of selected substantive characters outside gold (bridging punctuation and whitespace, never gold) that cover a clean lexical token -- so a selection that spills from a name into the sentence around it pays for the spill, and selecting a whole document is not a perfect span score. Full and partial coverage counts are separate.

Input texts, annotations, ignored regions, languages and duplicate counts must match across systems. Documents without surviving in-scope gold remain in scores: selections outside all gold spans and ignored regions contribute false positives. Macro precision includes all scored documents; macro recall and F1 include only documents with in-scope gold. Micro scores pool counts. Unavailable evidence is excluded from scores and its document and gold coverage is reported explicitly. SPY and Privasis precision uses incomplete gold.
"""

CONFIG: Final = """from pathlib import Path
import os
import pandas as pd
from IPython.display import display
from src.detection_bench.benchmarks import selection, replacement, mask_coverage, radar_ablations, radar_checkpoints
from src.detection_bench.benchmarks.eval import benchmark_files, is_complete
from src.detection_bench.benchmarks.registry import EVAL_BENCHMARK_NAMES
from src.detection_bench.common.paths import OUTPUTS_DIR, split_scrubbed_stem
from src.detection_bench.common.scrubber_names import RADAR_ABLATION_TAGS
from src.detection_bench.commands.eval_selection import evaluate_paths
# The 17 ablations in parameter order, then PII-RADAR: the un-ablated recipe at step 7810, its neighbouring
# checkpoints, and the paper's model.
REFERENCE_SYSTEMS = radar_ablations.REFERENCE_SYSTEMS
SCRUBBERS = radar_ablations.system_order([*RADAR_ABLATION_TAGS, *REFERENCE_SYSTEMS])
from src.detection_bench.benchmarks.kind_scope import claimed_scope
from src.detection_bench.benchmarks.labels import PII_KINDS
KIND_SCOPE = 'claimed'
if KIND_SCOPE not in ('pii', 'claimed', 'all'):
    raise ValueError(f'Unknown KIND_SCOPE {KIND_SCOPE!r}')
SHARED_POPULATION = None
OUT_TAG = '_radar_abl' + {'pii': '_pii_types', 'claimed': '', 'all': '_all_types'}[KIND_SCOPE] + ('' if SHARED_POPULATION else '_own_evidence')
EVAL_KINDS = frozenset(PII_KINDS) if KIND_SCOPE == 'pii' else None
SCOPES = {system: (sorted(claimed_scope(system, PII_KINDS)) if KIND_SCOPE == 'claimed'
                   else sorted(PII_KINDS) if KIND_SCOPE == 'pii' else 'ALL') for system in SCRUBBERS}
print(f'Category scope: {KIND_SCOPE}' + (' (claimed kinds below)' if KIND_SCOPE == 'claimed' else ' (project PII taxonomy)' if KIND_SCOPE == 'pii' else ' (every gold label)'))
# Every ablation and reference claims the same profile fields, so one row per distinct scope says it all.
scope_rows = pd.DataFrame([dict(scrubber=system, kinds=', '.join(kinds) if isinstance(kinds, list) else kinds)
                           for system, kinds in SCOPES.items()])
display(scope_rows.groupby('kinds').scrubber.agg(['count', 'first', 'last']).reset_index())
FORCE = os.environ.get('BENCHMARK_EVAL_FORCE', '0') == '1'
WORKERS = int(os.environ.get('BENCHMARK_EVAL_WORKERS', '64'))
"""

# `build` fills in `{copy_threshold!r}`; the doubled braces become the single braces of the notebook's own f-string.
THRESHOLD: Final = """# The copy threshold of the tables, set by the builder's `--copy-threshold`.
RADAR_COPY_THRESHOLD = {copy_threshold!r}
OUT_TAG += f'_{{RADAR_COPY_THRESHOLD}}'
"""

PATHS: Final = """print(selection.tokenizer_info())
paths = sorted(p for p in benchmark_files() if split_scrubbed_stem(p)[1] in SCRUBBERS)
complete_paths = [p for p in paths if is_complete(p)]
print("Incomplete runs:", [str(p) for p in paths if p not in complete_paths])
present = {(split_scrubbed_stem(p)[1], p.parent.name) for p in complete_paths}
missing = [(system, benchmark) for system in SCRUBBERS for benchmark in EVAL_BENCHMARK_NAMES
           if (system, benchmark) not in present]
print(f"{len(complete_paths)} complete runs of {len(SCRUBBERS)} systems x {len(EVAL_BENCHMARK_NAMES)} benchmarks; missing:", missing or "none")
# The sweep pools every benchmark of a system, so it reads only the systems complete on all seven.
COMPLETE_SYSTEMS = [system for system in SCRUBBERS
                    if all((system, benchmark) in present for benchmark in EVAL_BENCHMARK_NAMES)]
"""

AUDIT: Final = """from src.detection_bench.benchmarks.population_audit import audit_runs

population_audit = audit_runs(
    paths,
    SCRUBBERS,
    output=OUTPUTS_DIR / f"benchmark_masking_population_errors{OUT_TAG}.json",
)
display(pd.DataFrame(population_audit["runs"]))
"""

EVALUATE: Final = """results = evaluate_paths(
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
    raise RuntimeError("No complete runs")
"""

EVIDENCE_MD: Final = """## Selection evidence and gold coverage
Scores use reconstructed source masks or verified selection evidence. Rewriter evidence labels identify estimated alignment; these estimates are usable masking decisions, not proof of semantic privacy. Coverage includes all input documents and all surviving gold, including unavailable selections.
"""

EVIDENCE: Final = """coverage = pd.DataFrame([dict(benchmark=r['benchmark'], scrubber=r['scrubber'],
    records=r['records'], evidence=r['evidence'], failures=r['failures']) for r in results])
display(coverage)
POPULATION = replacement.verified_population(results, SCRUBBERS, include_estimated=True) if SHARED_POPULATION else None
shared, diagnostics = replacement.full_population(
    results, SCRUBBERS, scope_policy='per_scrubber' if KIND_SCOPE == 'claimed' else 'common', population=POPULATION, include_estimated=True)
expected = {'nemotron_test': 100000, 'pii_masking_300k_validation': 47728, 'privasis_zero_hard': 1149,
            'privasis_zero_vanilla': 1042, 'redact_full': 13427, 'spy_legal': 4197, 'spy_medical': 4491}
for benchmark, count in expected.items():
    assert shared.loc[shared.benchmark.eq(benchmark), 'documents'].eq(count).all(), benchmark
if SHARED_POPULATION:
    print('Shared population (documents every system can score):')
    display(pd.DataFrame([dict(benchmark=b, input_documents=expected.get(b), shared_documents=len(keys),
                               shared_share=len(keys) / expected[b] if b in expected else float('nan'))
                          for b, keys in POPULATION.items()]).round(3))
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
coverage.to_csv(OUTPUTS_DIR / f'benchmark_masking_evidence{OUT_TAG}.csv', index=False)
diagnostics.to_csv(OUTPUTS_DIR / f'benchmark_masking_coverage{OUT_TAG}.csv', index=False)
shared.to_csv(OUTPUTS_DIR / f'benchmark_masking_metrics{OUT_TAG}.csv', index=False)
"""

TABLES_MD: Final = """## Masking tables
The main notebook's micro tables, printed rather than written: the benchmarks are column groups over **Precision**,
**Recall** and **F1**, the systems are the rows (the ablations in parameter order, then PII-RADAR's runs, each named
by its label), and the best value of a column is bold with the runner-up underlined. The last group, **Micro avg
(complete gold)**, sums the selection and gold counts of the complete-gold benchmarks (Nemotron, 300k, REDACT) before
taking the rates; SPY and Privasis precision and F1 are greyed, since their gold names one person. `COVERAGE_MODE`
(`strict` by default, or `overlap`) controls both recalls and the recall used in F1. The long frame behind the tables is
`outputs/detection_bench/benchmark_masking_metrics{OUT_TAG}.csv`.
"""

TABLES: Final = """COVERAGE_MODE = 'strict'  # 'strict' or 'overlap'
tables = mask_coverage.tables(shared, SCRUBBERS, mode=COVERAGE_MODE,
                              label='tab:benchmark-masking' + OUT_TAG.replace('_', '-'))
for name in ('recall', 'precision', 'f1'):
    print(radar_ablations.rename_latex(tables[name], SCRUBBERS))
"""

SWEEP_MD: Final = """## Copy-threshold sweep of every system
Each system's source gate stores P(copy) for every source token, and the tables above count a token as selected when
its P(copy) lies below `RADAR_COPY_THRESHOLD`. This section re-reads every stored gate at each threshold of
`mask_coverage_sweep.COPY_THRESHOLD_GRID`, plus `RADAR_COPY_THRESHOLD` if the grid lacks it, on the same documents under
the same `KIND_SCOPE`, `COVERAGE_MODE` and `SHARED_POPULATION`: only the threshold moves, and nothing is decoded again.
A higher threshold selects a superset of the tokens, so recall never falls; precision usually does. `check_against`
confirms that the slice at `RADAR_COPY_THRESHOLD` reproduces every row of the tables. Only systems complete on all seven
benchmarks are swept. The long frame (one row per system, threshold, benchmark and level) is
`outputs/detection_bench/benchmark_masking_copy_threshold{OUT_TAG}.csv`. The first run scores 19 systems x 7 benchmarks x 6 thresholds
(~800 file evaluations, roughly 40 minutes at 24 workers); later runs load the caches.
"""

SWEEP: Final = """from src.detection_bench.benchmarks import mask_coverage_sweep
GRID = tuple(sorted({*mask_coverage_sweep.COPY_THRESHOLD_GRID, RADAR_COPY_THRESHOLD}))
print('Copy thresholds:', ', '.join(f'{t:g}' for t in GRID))
gated = [s for s in COMPLETE_SYSTEMS if selection.uses_copy_gate(s)]
print(f'Swept: {len(gated)} of {len(SCRUBBERS)} systems; left out (incomplete):',
      [s for s in SCRUBBERS if s not in gated] or 'none')
threshold_results = mask_coverage_sweep.evaluate_grid([p for p in complete_paths if split_scrubbed_stem(p)[1] in gated],
                                                      GRID, workers=WORKERS, force=FORCE,
                                                      supported_types_only=KIND_SCOPE == 'claimed', kinds=EVAL_KINDS)
threshold_sweep = radar_checkpoints.sweep_systems(
    threshold_results, gated, mode=COVERAGE_MODE, scope_policy='per_scrubber' if KIND_SCOPE == 'claimed' else 'common',
    population=POPULATION)
mask_coverage_sweep.check_against(threshold_sweep, shared, copy_threshold=RADAR_COPY_THRESHOLD, mode=COVERAGE_MODE)
threshold_sweep.to_csv(OUTPUTS_DIR / f'benchmark_masking_copy_threshold{OUT_TAG}.csv', index=False)
pooled = threshold_sweep[threshold_sweep.benchmark.eq(mask_coverage_sweep.POOLED_BENCHMARK)]
with pd.option_context('display.width', 250, 'display.max_rows', 100):
    for level in mask_coverage.LEVELS:
        print(f'{mask_coverage.LEVEL_NAMES[level]}-level F1, {mask_coverage.POOLED_HEAD} (complete gold), by copy threshold:')
        display(pooled[pooled.level.eq(level)].pivot(index='scrubber', columns='copy_threshold', values='f1')
                .reindex(radar_ablations.system_order(gated)).rename(index=radar_ablations.display_name).round(3))
"""

OVERVIEW_MD: Final = """## Overview at the table threshold
Every system at `RADAR_COPY_THRESHOLD`, read off the sweep (each value is a cell of the masking tables above). The first
table is the complete-gold micro average (Nemotron, 300k and REDACT, counts summed before the rate) with each score's
difference to PII-RADAR (step 7810) in percentage points; PII-RADAR's rows at steps 7029, 7810 and 8591 show how far the
recipe alone moves between neighbouring checkpoints, so a difference inside that range is no evidence of an effect. The
next two tables are recall alone per benchmark, token and span level: SPY and Privasis gold names one person, so their
precision measures the annotation.

At one threshold, an ablation that edits more buys recall with precision, so these tables alone cannot tell a better
gate from a shifted operating point. Each gate traces a precision-recall path over the copy-threshold grid. The next
table is the grid threshold with the best complete-gold F1 per system and level; the last is each system's recall where
its path reaches PII-RADAR (step 7810)'s precision at `RADAR_COPY_THRESHOLD`: the best recall with precision at or above
that target, interpolated linearly between grid thresholds (`radar_checkpoints.recall_at_precision`). `lower_bound`
marks a path still above the target at the grid's highest threshold, whose recall could rise further; NaN marks a
system whose precision never reaches the target on the grid. The loss ablations' long frame is written to
`outputs/detection_bench/radar_ablations/loss_weights{OUT_TAG}.csv`.

**How to read the figures.** The all-ablations figure (`radar_ablations.detection_overview_figure`) draws precision,
recall and F1 at `RADAR_COPY_THRESHOLD` for every ablation at once, token level on top and span level below, as
horizontal bars: one row per ablation, named once at the left by its table label, the parameters one group under the
other, so they can be compared on one scale; setting colours restart inside each group so they match that section, and
copy 0.1 / edit 0.1 appears in both loss groups. PII-RADAR's lines and band run down every panel. Each parameter
section then opens with one figure (`radar_ablations.detection_figure`): precision, recall and F1 at
`RADAR_COPY_THRESHOLD`, one panel each, token level on top and span level below. The bars are the parameter's
ablations, named by their setting and coloured in the fixed order of `plot_utils.COLORS_LIST`. The solid magenta line
is PII-RADAR (step 7810), the comparison every ablation is read against; the dashed one is PII-RADAR (ours); the grey
band is PII-RADAR's steps 7029-8591. Every panel's axis is zoomed to its values, so the bars do not start at 0: read
them against the lines. The second figure (`radar_ablations.tradeoff_figure`) draws the precision-recall paths over
the grid, from the
lowest threshold on the left to the highest on the right, each path's point at `RADAR_COPY_THRESHOLD` ringed;
PII-RADAR's other checkpoints are thin grey paths. Under the figures stand the section's rows of the overview tables,
beside PII-RADAR's. The all-ablations figure goes to `outputs/detection_bench/radar_ablations/`; the per-parameter figures (PDF and PNG) go
to `outputs/detection_bench/radar_ablations/by_parameter/`.
"""

OVERVIEW: Final = """import matplotlib.pyplot as plt
from src.detection_bench.common.plot_utils import setup_matplotlib
setup_matplotlib()
# Paper sizes and type (src/detection_bench/common/plot_utils.py) shown at 150 dpi; the written PNGs are drawn at 300.
plt.rcParams['figure.dpi'] = 150
# The tight bounding box of a saved figure is measured at the screen resolution while the PNG is drawn at 300 dpi, where
# text runs slightly longer; without a pad the title and the row labels lose their outer pixels.
plt.rcParams['savefig.pad_inches'] = 0.05
ABLATION_OUT = OUTPUTS_DIR / 'radar_ablations'
PARAMETER_OUT = ABLATION_OUT / 'by_parameter'
PARAMETER_OUT.mkdir(parents=True, exist_ok=True)
summary = radar_ablations.summary_table(threshold_sweep, RADAR_COPY_THRESHOLD)
summary.to_csv(ABLATION_OUT / f'summary{OUT_TAG}.csv')
recall_by_benchmark = {level: radar_ablations.benchmark_table(threshold_sweep, RADAR_COPY_THRESHOLD, metric='recall',
                                                              level=level)
                       for level in mask_coverage.LEVELS}
baseline_rows = radar_checkpoints.at_threshold(threshold_sweep, RADAR_COPY_THRESHOLD)
baseline_rows = baseline_rows[baseline_rows.scrubber.eq(radar_ablations.BASELINE)]
targets = dict(zip(baseline_rows.level, baseline_rows.precision))
best = radar_ablations.ordered(radar_checkpoints.best_thresholds(threshold_sweep))
matched = radar_ablations.ordered(radar_checkpoints.matched_precision(threshold_sweep, targets))
best.to_csv(ABLATION_OUT / f'best_thresholds{OUT_TAG}.csv', index=False)
matched.to_csv(ABLATION_OUT / f'matched_precision{OUT_TAG}.csv', index=False)
loss_frame = radar_ablations.loss_weight_frame(threshold_sweep, RADAR_COPY_THRESHOLD)
loss_frame.to_csv(ABLATION_OUT / f'loss_weights{OUT_TAG}.csv', index=False)
with pd.option_context('display.max_rows', 100, 'display.width', 250, 'display.max_columns', 40):
    display(summary.round(4))
    for level, table in recall_by_benchmark.items():
        table.to_csv(ABLATION_OUT / f'recall_by_benchmark_{level}{OUT_TAG}.csv')
        print(f'{mask_coverage.LEVEL_NAMES[level]}-level recall per benchmark, copy threshold {RADAR_COPY_THRESHOLD:g}:')
        display(table.round(4))
    print(f'Target precision: {radar_ablations.display_name(radar_ablations.BASELINE)} at copy threshold '
          f'{RADAR_COPY_THRESHOLD:g}:', {level: round(value, 4) for level, value in targets.items()})
    display(best.pivot(index='scrubber', columns='level', values=['copy_threshold', 'precision', 'recall', 'f1'])
            .reindex(radar_ablations.system_order(best.scrubber)).rename(index=radar_ablations.display_name).round(4))
    display(matched.pivot(index='scrubber', columns='level', values=['recall', 'fnr', 'lower_bound'])
            .reindex(radar_ablations.system_order(matched.scrubber)).rename(index=radar_ablations.display_name)
            .round(4))


def show_parameter(parameter: str) -> None:
    # One parameter's two figures, written and shown, then its rows of the overview tables beside PII-RADAR's.
    slug = radar_ablations.PARAMETER_SLUGS[parameter]
    figures = {
        f'{slug}_detection{OUT_TAG}': radar_ablations.detection_figure(threshold_sweep, parameter,
                                                                       RADAR_COPY_THRESHOLD),
        f'{slug}_tradeoff{OUT_TAG}': radar_ablations.tradeoff_figure(threshold_sweep, parameter,
                                                                     marked_threshold=RADAR_COPY_THRESHOLD),
    }
    print('\\n'.join(str(path) for path in mask_coverage_sweep.write_figures(figures, PARAMETER_OUT)))
    for figure in figures.values():
        display(figure)
        plt.close(figure)
    systems = [*radar_ablations.parameter_groups(gated)[parameter], *radar_ablations.RADAR_LINES]
    with pd.option_context('display.max_rows', 100, 'display.width', 250, 'display.max_columns', 40):
        display(summary.reindex(systems).round(4))
        display(matched.pivot(index='scrubber', columns='level', values=['recall', 'lower_bound'])
                .reindex(systems).rename(index=radar_ablations.display_name).round(4))
"""

ALL_ABLATIONS_MD: Final = """## All ablations
One figure (`radar_ablations.detection_overview_figure`) with every ablation as a row of horizontal bars, named once
at the left by its table label: precision, recall and F1 at `RADAR_COPY_THRESHOLD`, token then span, so the parameters
can be compared on one scale. The rows run parameter by parameter, a gap between two; setting colours restart inside
each group so they match that parameter's section, and copy 0.1 / edit 0.1 appears in both loss groups. The
precision-recall paths stay in the per-parameter sections, the recall at matched precision in the tables. Written to
`outputs/detection_bench/radar_ablations/all_detection{OUT_TAG}.{pdf,png}`.
"""

ALL_ABLATIONS: Final = """figures = {
    f'all_detection{OUT_TAG}': radar_ablations.detection_overview_figure(threshold_sweep, RADAR_COPY_THRESHOLD),
}
print('\\n'.join(str(path) for path in mask_coverage_sweep.write_figures(figures, ABLATION_OUT)))
for figure in figures.values():
    display(figure)
    plt.close(figure)
"""

# One markdown and one code cell per ablated parameter, in `radar_ablations.PARAMETERS` order; each names the module
# constant it shows, so the notebook reads `show_parameter(radar_ablations.ATTENTION)` rather than a bare string.
PARAMETER_CONSTANTS: Final = ("ATTENTION", "BACKBONE", "PROFILE", "SPAN_OBJECTIVE", "FRAMES", "EDIT_WEIGHT",
                              "EQUAL_WEIGHTS")
if tuple(getattr(radar_ablations, name) for name in PARAMETER_CONSTANTS) != radar_ablations.PARAMETERS:
    raise RuntimeError("PARAMETER_CONSTANTS no longer names radar_ablations.PARAMETERS in order")
# The gate is all this notebook reads, so the objective sections add what that means for them.
GATE_NOTES: Final = {
    "SPAN_OBJECTIVE": " The objective trains the writer; here it shows only through the gate trained beside it.",
    "FRAMES": " The frames feed the writer; here they show only through the gate trained beside it.",
}
def parameter_markdown(name: str) -> str:
    """The heading and introduction of the section of the parameter `radar_ablations.<name>`."""
    parameter = getattr(radar_ablations, name)
    return f"## {parameter}\n{radar_ablations.PARAMETER_DESCRIPTIONS[parameter]}{GATE_NOTES.get(name, '')}\n"


PARAMETER_CELLS: Final = tuple(
    cell
    for index, name in enumerate(PARAMETER_CONSTANTS)
    for cell in (
        (f"abl-{15 + 2 * index:02d}", MARKDOWN, parameter_markdown(name)),
        (f"abl-{16 + 2 * index:02d}", CODE, f"show_parameter(radar_ablations.{name})\n"),
    )
)

# Cell ids are stable, so a rebuild replaces cells one for one.
CELLS: Final = (
    ("abl-00", CODE, MAGIC),
    ("abl-01", MARKDOWN, INTRO),
    ("abl-02", CODE, CONFIG),
    (THRESHOLD_CELL, CODE, THRESHOLD),
    ("abl-04", CODE, PATHS),
    ("abl-05", CODE, AUDIT),
    ("abl-06", CODE, EVALUATE),
    ("abl-07", MARKDOWN, EVIDENCE_MD),
    ("abl-08", CODE, EVIDENCE),
    ("abl-09", MARKDOWN, TABLES_MD),
    ("abl-10", CODE, TABLES),
    ("abl-11", MARKDOWN, SWEEP_MD),
    ("abl-12", CODE, SWEEP),
    ("abl-13", MARKDOWN, OVERVIEW_MD),
    ("abl-14", CODE, OVERVIEW),
    ("abl-14b", MARKDOWN, ALL_ABLATIONS_MD),
    ("abl-14c", CODE, ALL_ABLATIONS),
    *PARAMETER_CELLS,
)
KERNELSPEC: Final = {"display_name": ".venv", "language": "python", "name": "python3"}

app = typer.Typer(add_completion=False)


def build(copy_threshold: float) -> dict:
    """The notebook as nbformat-4 JSON, every code cell unexecuted and its tables at `copy_threshold`."""
    cells = []
    for cell_id, kind, template in CELLS:
        source = template.format(copy_threshold=copy_threshold) if cell_id == THRESHOLD_CELL else template
        cell = {"cell_type": kind, "id": cell_id, "metadata": {}, "source": source.splitlines(keepends=True)}
        if kind == CODE:
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    metadata = {"kernelspec": KERNELSPEC, "language_info": {"name": "python"}}
    return {"cells": cells, "metadata": metadata, "nbformat": 4, "nbformat_minor": 5}


def is_executed(path: Path) -> bool:
    """Whether the notebook on disk holds any code-cell output."""
    notebook = json.loads(path.read_text(encoding="utf-8"))
    return any(cell.get("outputs") for cell in notebook["cells"] if cell["cell_type"] == CODE)


def target_for(copy_threshold: float) -> Path:
    """`TARGET` at the default copy threshold, and a sibling named after any other one (`..._0.95.ipynb`)."""
    return (
        TARGET
        if copy_threshold == DEFAULT_COPY_THRESHOLD
        else TARGET.with_name(f"{TARGET.stem}_{copy_threshold!r}{TARGET.suffix}")
    )


@app.command()
def main(
    force: bool = typer.Option(False, help="Replace a notebook that already holds outputs."),
    copy_threshold: float = typer.Option(
        PAPER_COPY_THRESHOLD,
        min=0.0,
        max=1.0,
        help="Copy threshold of the tables. Each value other than 0.9 gets its own notebook.",
    ),
) -> None:
    """Write the ablation notebook; refuse to overwrite an executed one unless forced."""
    target = target_for(copy_threshold)
    if target.exists() and is_executed(target) and not force:
        sys.exit(f"{target} holds outputs; pass --force to replace it")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(build(copy_threshold), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {target} ({len(CELLS)} cells)")


if __name__ == "__main__":
    app()
