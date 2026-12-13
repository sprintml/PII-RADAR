"""Build `notebooks/benchmark_shape_eval_ablations.ipynb`: the replacement-shape evaluation over the PII-RADAR ablations.

    uv run python -m src.detection_bench.commands._build_benchmark_shape_eval_ablations_nb
    uv run python -m src.detection_bench.commands._build_benchmark_shape_eval_ablations_nb --force   # replace an executed notebook

The cells follow `notebooks/benchmark_shape_eval_radar.ipynb`, the checkpoint twin of `benchmark_shape_eval.ipynb`,
with one section per ablated parameter (`src/detection_bench/benchmarks/radar_ablations.py`: the parameter's ablations as bars
against PII-RADAR's lines) and a summary against PII-RADAR (step 7810) in place of the training curves. Only this notebook is written, and an
executed notebook is only replaced with `--force`, so its outputs never vanish by accident. Execute it on slurm:

    NOTEBOOK=notebooks/benchmark_shape_eval_ablations.ipynb BENCHMARK_EVAL_WORKERS=24 \
        sbatch -c 24 --mem=96G --time=02:30:00 bash_scripts/detection_bench/run_benchmark_eval_nb.sbatch
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Final

import typer

from src.detection_bench.benchmarks import radar_ablations

TARGET: Final = Path("notebooks/benchmark_shape_eval_ablations.ipynb")
CODE: Final = "code"
MARKDOWN: Final = "markdown"

MAGIC: Final = """%cd ..
%load_ext autoreload
%autoreload 2
"""

INTRO: Final = """# PII-RADAR ablations: replacement shape at step 7810

The replacement-shape evaluation of `benchmark_shape_eval.ipynb`, run across the ablations of PII-RADAR's training
recipe instead of across rewriters; `benchmark_eval_ablations.ipynb` scores the same runs on masking coverage. The
ablations were exported on 10-09 (30 and 100 frames per token on 11-08 and 11-09) as PII-RADAR revisions `abl_<variant>`
of that recipe (final_radar), and every run stopped at step 7810 of its schedule with the LR schedule kept: they compare
with one another and with PII-RADAR's recipe at the same step, not with a finished run. Each scrubbed the seven
benchmarks under its own tag `radar_abl_<variant>`
(`bash_scripts/detection_bench/run_radar_ablations.sbatch`, for 30 and 100 frames `bash_scripts/detection_bench/run_radar_revision_items.sbatch`: unsharded,
seed 0, decoded at the export's copy threshold 0.5).

- **Architecture**: causal instead of bidirectional attention; the Qwen3-4B backbone instead of Qwen3-0.6B; no profile
  (the model reads the document alone).
- **Objective**: each span's frames trained by cross-entropy and read left to right up to a PAD, instead of CTC; 3, 5,
  30 or 100 frames per source token instead of 10 (3 and 5 on data rebuilt for their frame count, 30 and 100 on
  PII-RADAR's own data).
- **Loss weights**: copy / edit loss weights other than PII-RADAR's 0.1 / 2 -- the copy weight kept at 0.1 with edit
  weights 0.1, 0.5, 5 and 10, and equal weights from 0.1 to 10.

The references (`radar_ablations.REFERENCE_SYSTEMS`) are PII-RADAR runs, drawn as lines in every figure.
**PII-RADAR (step 7810)** (`radar_ckpts_7810`) is the un-ablated recipe at the ablations' step, from its seed-33243
rerun (no un-ablated run of the ablations' own seed was saved at step 7810): the comparison every ablation is read
against, a solid line. The same rerun's checkpoints 7029 and 8591, one save interval either side, show how far the
recipe alone moves between neighbouring checkpoints; the figures shade the range of the three as a grey band, a crude
noise band rather than a confidence interval. **PII-RADAR (ours)** (`pii_radar`) is the paper's model, the
recipe trained to the end (20,086 steps), a dashed line. *Ground Truth*, the benchmarks' own values, is a dotted red line
where a measure has one.

The masking notebook reads PII-RADAR's source gate, the tokens it decides to edit. This one reads what the decoder wrote into
the spans it replaced, so the objective ablations, which change the writer, show here directly.

- **Validity**: the share of replaced spans of the verifiable kinds whose surrogate is valid, invalid or a placeholder,
  pooled and per kind.
- **Profile fidelity**: the share of replaced spans whose surrogate is the conditioning profile's value (as written or
  reformatted), another profile field, or not from the profile, pooled and per kind.
- **Value pools**: how concentrated each system's surrogates are (the share held by its 100 most frequent values, and
  distinct values per replaced span), per kind; the top values of four systems.
- **Overview**: every pooled measure per system, with its difference to PII-RADAR (step 7810).
- **All ablations**: one figure with every parameter's bars on a shared axis for the pooled measures, so the parameters
  can be compared on one scale.
- **One section per ablated parameter**: attention, backbone, profile conditioning, span objective, frames per token,
  the edit loss weight at copy 0.1, and copy = edit loss weight. Each draws the parameter's ablations as bars against
  PII-RADAR's lines: the pooled measures, then validity, profile fidelity and the value pools per kind.

**Which runs are read.** A pooled share mixes the benchmarks in proportion to their replaced spans, and Nemotron holds
more than half of them, so a system that misses a benchmark does not compare with the rest: only the systems complete on
all seven benchmarks are read (`SYSTEMS`), and the setup cell names the others. On 10-13 three ablations were rerun:
Qwen3-4B on every benchmark (its first scrubs ran out of host memory at 32 GB), and causal and copy 2 / edit 2 on
Nemotron (and SPY medical), whose first runs hit their time limits.

**One profile per document, and a chance level.** The sampled surrogate profiles depend on the seed and the document,
not on the weights, so every conditioned ablation and every reference is conditioned on the same identity in each
document. The ablation without a profile conditions on none, so its surrogates cannot come from one. Read against the
identity the others drew for the same document (`radar_ablations.borrowed_profiles`), it measures how often a surrogate
matches a profile value by chance -- the hatched bar in the profile panels.

Every export carries `_radar_abl` in its name (`OUT_TAG`): the tables land in `outputs/detection_bench/radar_ablations/`, the all-ablations
figure beside them, and the parameter figures in `outputs/detection_bench/radar_ablations/by_parameter/`, beside the masking notebook's
files and never over them. Left out: the per-system provenance breakdown of the main notebook (run it there for one
system) and the on-screen rank-frequency curves (the figures are still written).

### Scoring (as in `benchmark_shape_eval.ipynb`)

The rewriters' replacements of the **verifiable** PII kinds only: `structural_checks.VERIFIABLE_KINDS` (e-mail, phone, card number, date of birth, SSN, national ID, tax ID, IPv4, IPv6), the kinds a structural rule can check; names, places, passports and account numbers have none and are out (`KINDS` in the next cell). The ablations and the references, raw outputs (no copy-threshold gate), pooled over the seven benchmarks. Three questions: is what stands in a replaced span a valid value of its kind; does PII-RADAR write the values of the profile it was conditioned on; how concentrated is each system's pool of values.

`KIND_SCOPE` is the masking notebook's (`notebooks/benchmark_eval.ipynb`) and means the same thing here, so both read one population: `claimed` (default) keeps, per system, the kinds inside the project's `PII_KINDS` taxonomy that the system itself promises (`kind_scope.claimed_scope`) -- every ablation and reference claims PII-RADAR's kinds, so all of them read the same population; `pii` keeps the taxonomy for every system alike; `all` keeps every replaced span. The verifiable kinds all lie inside the taxonomy, so `pii` differs from `all` only in the conditioning section. The scope is applied to the span rows (`kind_scope.restrict_spans`) and to the eval caches the value pools are read from (`kind_scope.restrict_results_to_claimed`), which is the same filter the masking tables apply. Exports carry the notebook's own suffix after `_radar_abl`: none under `claimed`, `_pii_types` and `_all_types` under the other two. *Ground Truth* is a benchmark rather than a system and keeps the shared scope under every setting.

The span rows come from one eval-identical pass per scrubbed file (`src/detection_bench/benchmarks/replaced_spans.py`: every replaced span with its document's language, region and locale and, for PII-RADAR, its profile), cached as parquet in `data/detection_bench/eval/benchmarks/replaced_spans/`. A missing table is built here, so execute on the cluster: `NOTEBOOK=notebooks/benchmark_shape_eval_ablations.ipynb BENCHMARK_EVAL_WORKERS=24 sbatch -c 24 --mem=96G bash_scripts/detection_bench/run_benchmark_eval_nb.sbatch` (or build the tables first with `sbatch bash_scripts/detection_bench/extract_replaced_spans.sbatch --scrubber radar_abl_<variant> ...`).
"""

CONFIG: Final = r"""from dataclasses import replace
from pathlib import Path
import os
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display
from src.detection_bench.benchmarks import eval as bench
from src.detection_bench.benchmarks import (kind_scope, mask_coverage_sweep, radar_ablations, radar_checkpoints, radar_conditioning,
                            replaced_spans, structural_checks, surrogate_outcomes)
from src.detection_bench.benchmarks.labels import PII_KINDS
from src.detection_bench.benchmarks.registry import EVAL_BENCHMARK_NAMES
from src.detection_bench.benchmarks.validity import GOLD
from src.detection_bench.common.paths import OUTPUTS_DIR, split_scrubbed_stem
from src.detection_bench.common.plot_utils import setup_matplotlib
from src.detection_bench.common.scrubber_names import RADAR_ABLATION_TAGS
setup_matplotlib()
# Paper sizes and type (src/detection_bench/common/plot_utils.py) shown at 150 dpi; the written PNGs are drawn at 300.
plt.rcParams['figure.dpi'] = 150
# The tight bounding box of a saved figure is measured at this screen resolution while the PNG is drawn at 300 dpi,
# where text runs slightly longer; without a pad the longest rotated labels lose their first letters.
plt.rcParams['savefig.pad_inches'] = 0.05
WORKERS = int(os.environ.get('BENCHMARK_EVAL_WORKERS', '4'))
KIND_SCOPE = 'claimed'  # 'claimed' | 'pii' | 'all', as in notebooks/benchmark_eval.ipynb
if KIND_SCOPE not in ('pii', 'claimed', 'all'):
    raise ValueError(f'Unknown KIND_SCOPE {KIND_SCOPE!r}')
OUT_TAG = '_radar_abl' + {'pii': '_pii_types', 'claimed': '', 'all': '_all_types'}[KIND_SCOPE]
SCOPE_KINDS = None if KIND_SCOPE == 'all' else frozenset(PII_KINDS)
PER_SCRUBBER = KIND_SCOPE == 'claimed'
KINDS = structural_checks.VERIFIABLE_KINDS if SCOPE_KINDS is None else tuple(
    kind for kind in structural_checks.VERIFIABLE_KINDS if kind in SCOPE_KINDS)
# The 17 ablations in parameter order, then PII-RADAR: the un-ablated recipe at step 7810, its neighbouring
# checkpoints, and the paper's model.
REFERENCE_SYSTEMS = radar_ablations.REFERENCE_SYSTEMS
CANDIDATES = radar_ablations.system_order([*RADAR_ABLATION_TAGS, *REFERENCE_SYSTEMS])
# The ablation without a profile; the conditioning section reads it against PII-RADAR (step 7810)'s profiles, as a
# chance level.
CONTROL = 'radar_abl_unconditioned'
ABLATION_OUT = OUTPUTS_DIR / 'radar_ablations'
ABLATION_OUT.mkdir(parents=True, exist_ok=True)
PARAMETER_OUT = ABLATION_OUT / 'by_parameter'
PARAMETER_OUT.mkdir(parents=True, exist_ok=True)
"""

RUNS: Final = r"""paths = sorted(p for p in bench.benchmark_files() if split_scrubbed_stem(p)[1] in CANDIDATES)
complete_paths = [p for p in paths if bench.is_complete(p)]
print('Incomplete runs:', [str(p) for p in paths if p not in complete_paths])
present = {(split_scrubbed_stem(p)[1], p.parent.name) for p in complete_paths}
missing = [(s, b) for s in CANDIDATES for b in EVAL_BENCHMARK_NAMES if (s, b) not in present]
print(f'{len(complete_paths)} complete runs of {len(CANDIDATES)} systems x {len(EVAL_BENCHMARK_NAMES)} benchmarks; '
      'missing:', missing or 'none')
# A pooled share mixes the benchmarks by their replaced spans, so only the systems complete on all seven compare.
SYSTEMS = [s for s in CANDIDATES if all((s, b) in present for b in EVAL_BENCHMARK_NAMES)]
LEFT_OUT = [s for s in CANDIDATES if s not in SYSTEMS]
if any(s in LEFT_OUT for s in REFERENCE_SYSTEMS):
    raise RuntimeError(f'Incomplete references: {[s for s in REFERENCE_SYSTEMS if s in LEFT_OUT]}')
print('Left out (not complete on all seven benchmarks):',
      ', '.join(radar_ablations.display_name(s) for s in LEFT_OUT) or 'none')
rewriter_paths = [p for p in complete_paths if split_scrubbed_stem(p)[1] in SYSTEMS]
NAMES = {s: radar_ablations.display_name(s) for s in SYSTEMS}
print(f'{len(SYSTEMS)} systems:', ', '.join(NAMES.values()))
print('Kinds:', ', '.join(KINDS))
SCOPES = {s: sorted(kind_scope.claimed_scope(s, SCOPE_KINDS)) if PER_SCRUBBER else 'ALL' if SCOPE_KINDS is None
          else sorted(SCOPE_KINDS) for s in SYSTEMS}
print(f'Category scope: {KIND_SCOPE}' + (' (claimed kinds below)' if PER_SCRUBBER else
      ' (project PII taxonomy)' if SCOPE_KINDS is not None else ' (every gold label)'))
# Every ablation and reference claims the same profile fields, so one row per distinct scope says it all.
scope_rows = pd.DataFrame([dict(scrubber=s, verifiable_kinds=', '.join(k for k in KINDS if SCOPES[s] == 'ALL' or k in SCOPES[s]),
                                kinds=SCOPES[s] if SCOPES[s] == 'ALL' else ', '.join(SCOPES[s])) for s in SYSTEMS])
display(scope_rows.groupby(['verifiable_kinds', 'kinds']).scrubber.agg(['count', 'first', 'last']).reset_index())
"""

VALIDITY_MD: Final = """## What stands in the replaced spans
Every gold span of a verifiable kind a rewriter replaced (a placeholder or a regenerated value stands there; kept, deleted and ambiguous spans are not replacements) falls in one of three categories, in precedence order: **Placeholder** (`shapes.PLACEHOLDER_RE`: `anonymized_email_001`, `[Name]`, `@example.com`); **Invalid** (a shape problem: the kind's shape regex rejects the surrogate, or the kind's structural rule does); otherwise **Valid**. The rules (`src/detection_bench/benchmarks/structural_checks.py`, which holds the full inventory) ask how a value is **written**, never whether it could have been **issued**: no checksum (no Luhn, no national check digits), no numbering plan, no card network prefix, no SSA range. A surrogate outside an allocated block is a good surrogate, and the benchmarks' own synthetic values fail those tests as often as any rewriter does -- ground-truth phone validity rose from 0.73 to 0.98 when the numbering plan came out.

- e-mail: a dot-atom address whose host ends in a suffix of the Public Suffix List; `[at]` / `(dot)` spellings count;
- phone: 8 to 15 digits before any extension and not all zeros, outside the NANP range reserved for fiction (555-0100..0199), which announces itself as unreal; no country is consulted, since the digit count is the same everywhere;
- card number: 13 to 19 digits in a standard grouping (one separator kind, 4-4-4-4 with a possibly short last group, or the Amex 4-6-5);
- date of birth: a real calendar day, an age of 0 to 120 on the data universe date;
- SSN: a three-two-four number with one consistent separator (`123-45-6789`, `123 45 6789`, `123456789`), or, in the slot of an identity of a country other than the US (PII-RADAR's profile region, the document's region, locale or language), that country's national ID, checked like one: PII-RADAR's profiles carry a national ID and no SSN, and pii-masking-300k's own SSN slots hold other countries' social numbers (the Swiss AHV, the French NIR);
- national and tax ID: an identifier of plausible length with enough digits;
- IPv4 / IPv6: an address of either version in either slot, private and other special-purpose blocks included (only the form is checked, not whether it routes): pii-masking-300k labels every IP address IPv4, its IPv6 addresses included, and an address of the other version is still an IP address.

*Ground Truth* is the benchmarks' own values under the same rules. The pooled columns mix the kinds in each system's proportions, so read them with the per-kind panels. Tables, LaTeX (`tab:replacement-outcomes-radar-abl`, `tab:replacement-validity-radar-abl`) and the bar figures in `outputs/detection_bench/radar_ablations/surrogate_outcomes/`; the table after the figures names the rules the other surrogates break, top three per cell, and the last one splits each system's valid share of the SSN and IP slots into a value of the slot's kind (`valid`) and the alternative the slot takes (`as_national_id`: a non-US identity's national ID; `as_other_version`: an address of the other IP version).

Below, the pooled frame and the stacked bars hold one column per system: the ablations in parameter order, then
PII-RADAR's runs, the Ground Truth last. The parameter sections at the end draw the valid share per kind for each
parameter's ablations against PII-RADAR's lines. The ablation without a profile is graded like the others, but it has no profile region: its SSN slots take
a national ID only where the document itself names a non-US identity (region, locale or language).
"""

VALIDITY: Final = r"""replaced = replaced_spans.load_many(rewriter_paths, workers=WORKERS)
gold = replaced_spans.load_gold(EVAL_BENCHMARK_NAMES)
spans = kind_scope.restrict_spans(replaced.spans, SCOPE_KINDS, per_scrubber=PER_SCRUBBER)
profiles = replaced.profiles
print(f'Replaced spans: {len(replaced.spans):,} loaded, {len(spans):,} inside the {KIND_SCOPE} scope')
del replaced
outcomes = surrogate_outcomes.build(spans, gold, kinds=KINDS, order=SYSTEMS, names=NAMES)
# The main notebook's floats carry the module's labels; these get their own.
outcomes = replace(
    outcomes,
    latex=outcomes.latex.replace('{tab:replacement-outcomes}', '{tab:replacement-outcomes-radar-abl}'),
    valid_latex=outcomes.valid_latex.replace('{tab:replacement-validity}', '{tab:replacement-validity-radar-abl}'),
)
print('\n'.join(str(path) for path in surrogate_outcomes.write(
    outcomes, ABLATION_OUT / 'surrogate_outcomes', stem=f'replacement_outcomes{OUT_TAG}')))
with pd.option_context('display.max_rows', 100):
    display(outcomes.pooled.rename(index=surrogate_outcomes.display_names(NAMES)).round(3))
"""

VALIDITY_FIGURES: Final = r"""with pd.option_context('display.max_rows', 100, 'display.width', 250):
    display(outcomes.by_kind.rename(columns=surrogate_outcomes.display_names(NAMES)).T.round(3))
for figure in (outcomes.bars, outcomes.legend, *outcomes.kind_bars.values()):
    display(figure)
plt.close('all')  # shown once: the inline backend would draw every still-open figure again
with pd.option_context('display.max_rows', 300, 'display.width', 250, 'display.max_colwidth', 80):
    display(outcomes.reasons.round(3))
    display(outcomes.accepted.rename(index=surrogate_outcomes.display_names(NAMES)).round(3))
"""

CONDITIONING_MD: Final = """## Does each ablation write its profile's values
PII-RADAR samples a target profile per document and rewrites the replaced gold spans from it. Each surrogate is compared with that profile's value for the span's kind (derived forms included: a full name from the given and last name, a username from the e-mail's local part): as written, then normalized (a date is read in the document's language or without one), then as a near copy (normalized Levenshtein distance at most 0.3 on a value of at least four characters, never for dates); a surrogate that matches none of these is swept against the profile's other fields. The bars have four classes: **Profile value, as written**, **Profile value, reformatted** (normalized matches and near copies), **Another profile field**, and **Not from the profile**. Only replaced spans count (kept, deleted and ambiguous spans are out), of the kinds the profile has a field for inside the notebook's kind scope.

**Addresses are left out** (`radar_conditioning.EXCLUDED_KINDS`): the benchmarks cut an address span differently -- the house number and the street (Nemotron-PII, SPY), the whole postal address inside a phrase (Privasis-Zero, REDACT), a unit designator such as `Townhouse 612` (pii-masking-300k) -- and PII-RADAR rewrites an address piece by piece, so a whole-span comparison reads its partial copies as not from the profile. Street, city and postcode are read where a benchmark labels them. Rules in `src/detection_bench/benchmarks/radar_conditioning.py`.

Here the check runs once per system on that system's own rows (cached under `replaced_spans.CACHE_DIR / 'conditioning'`;
the rows are re-indexed per system, so a rerun of one ablation leaves the other systems' caches valid) and is collapsed
to its tables; the parameter sections draw the four classes pooled over the kinds and the share **from the profile**
(as written or reformatted) per kind, cells under 50 replaced spans left out (`n/a`). The per-system figures and LaTeX floats
of the main notebook are not written.

**The chance level.** The ablation without a profile is scored against the profile every other run drew for the same
document (`radar_ablations.borrowed_profiles`, which refuses documents that do not line up). It never saw that profile,
so whatever of it matches -- a common city, a year of birth, a frequent given name -- matches by chance: its open dot is
the floor under every conditioned run's share, hatched in the parameter sections. Its spans are its own replacements, not the conditioned runs' spans, so
the floor is read off a slightly different set of spans.
"""

CONDITIONING: Final = r"""FROM_PROFILE = f'{radar_conditioning.FROM_PROFILE_SHARE}_{radar_conditioning.OWN}'
CHANCE_LABEL = "Chance level: profile off, read against PII-RADAR's profiles"


def own_rows(frame: pd.DataFrame, scrubber: str) -> pd.DataFrame:
    # The conditioning cache key hashes the rows with their index: one system's rows, re-indexed from 0, keep their key
    # when another system's file joins the stacked tables.
    return (frame[frame[replaced_spans.SCRUBBER].eq(scrubber)].reset_index(drop=True)
            .astype({replaced_spans.RECORD_ID: 'int64'}))


def conditioning_tables(scrubber: str, lent: pd.DataFrame, *, name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Only the per-kind tables are kept: the categorized rows of every system do not fit in memory side by side.
    scope = kind_scope.claimed_scope(scrubber, SCOPE_KINDS) if PER_SCRUBBER else SCOPE_KINDS
    kinds = tuple(k for k in radar_conditioning.PROFILE_KINDS if scope is None or k in scope)
    conditioning = radar_conditioning.build(own_rows(spans, scrubber), lent, scrubber=scrubber, kinds=kinds,
                                            benchmarks=EVAL_BENCHMARK_NAMES, name=name, workers=WORKERS,
                                            cache_dir=replaced_spans.CACHE_DIR / 'conditioning',
                                            merge_near_copies=True)
    plt.close('all')
    return conditioning.own, conditioning.summary


conditioning_own, conditioning_summary = {}, {}
for scrubber in [s for s in SYSTEMS if s in set(profiles[replaced_spans.SCRUBBER])]:
    conditioning_own[scrubber], conditioning_summary[scrubber] = conditioning_tables(
        scrubber, own_rows(profiles, scrubber), name=NAMES[scrubber])
if CONTROL in SYSTEMS:
    lent = radar_ablations.borrowed_profiles(profiles, spans, recipient=CONTROL)
    conditioning_own[CONTROL], conditioning_summary[CONTROL] = conditioning_tables(
        CONTROL, lent, name=f'{NAMES[CONTROL]} (baseline profiles)')
pooled_conditioning = radar_checkpoints.conditioning_rows(conditioning_own, label=radar_conditioning.ALL_KINDS)
pooled_conditioning = pooled_conditioning.reindex(radar_ablations.system_order(pooled_conditioning.index))
spans_by_kind = radar_checkpoints.kind_columns(conditioning_summary, radar_conditioning.SPANS)
from_profile = radar_checkpoints.kind_columns(conditioning_summary, FROM_PROFILE).where(
    spans_by_kind >= radar_conditioning.MIN_CELL_SPANS)
profile_kinds = [k for k in (radar_conditioning.ALL_KINDS, *radar_conditioning.PROFILE_KINDS) if k in from_profile.index]
from_profile = from_profile.reindex(index=profile_kinds, columns=radar_ablations.system_order(from_profile.columns))
pooled_conditioning.to_csv(ABLATION_OUT / f'conditioning_pooled{OUT_TAG}.csv')
from_profile.to_csv(ABLATION_OUT / f'conditioning_from_profile_by_kind{OUT_TAG}.csv')
with pd.option_context('display.max_rows', 100, 'display.width', 250):
    display(pooled_conditioning.rename(index=NAMES).round(3))
    display(from_profile.rename(columns=NAMES).T.round(3))
categories = [c for c in radar_conditioning.MERGED_CATEGORIES if c in pooled_conditioning.columns]
"""

POOLS_MD: Final = """## How concentrated each value pool is
The value pools of the main notebook, per system: per (system, kind) every value a system put in the kind's replaced
spans is ranked by the spans it stands in (`src/detection_bench/benchmarks/value_ranks.py`, read from the span-eval caches, cells under
50 replaced spans left out). The parameter sections read two numbers of each cell: the share of the cell's replaced spans held by
its 100 most frequent values (a stock-value pool sits near 1, a large population near 0), and the distinct values per
replaced span. *Ground Truth*, the benchmarks' own values ranked the same way, is in the tables but not drawn: its pools
sit far from every system's (an IPv6 top-100 share of 0.42 against 0.09) and its line would squeeze the bars. The cell
first checks the replaced-span tables above against these caches (the same pass, so no cell may disagree) and stops on
a stale cache. The rank-frequency figures are written to `outputs/detection_bench/radar_ablations/value_ranks/` but not shown.
"""

POOLS: Final = r"""from src.detection_bench.benchmarks import value_ranks, variety
span_results = bench.evaluate_or_load_many(rewriter_paths, workers=WORKERS)
span_results = (kind_scope.restrict_results_to_claimed(span_results, SCOPE_KINDS) if PER_SCRUBBER
                else kind_scope.restrict_results(span_results, SCOPE_KINDS))
disagreeing = replaced_spans.agreement(spans, span_results)
if not disagreeing.empty:
    stale = ', '.join(sorted(set(disagreeing[replaced_spans.SCRUBBER])))
    raise RuntimeError(f'{len(disagreeing):,} cells disagree with the span-eval caches of {stale}; re-score them: '
                       f'SCRUBBERS="{stale}" FORCE=1 sbatch bash_scripts/detection_bench/warm_benchmark_eval.sbatch')
gold_by_benchmark = {b: kind_scope.restrict_gold_counters(variety.gold_counters_or_load(b), KINDS).values
                     for b in EVAL_BENCHMARK_NAMES}
ranks = value_ranks.build(span_results, gold_by_benchmark, kinds=KINDS, order=SYSTEMS, names=NAMES,
                          top=value_ranks.TOP_RANKS)
del span_results
print('\n'.join(str(path) for path in value_ranks.write(ranks, ABLATION_OUT / 'value_ranks',
                                                        stem=f'value_ranks{OUT_TAG}')))
plt.close('all')  # the rank-frequency curves are written above, not read on screen
# Cells under the span floor say nothing about concentration, as in the curves.
cells = value_ranks.drawn(ranks.cells)
cells = cells.assign(distinct_per_span=cells[value_ranks.DISTINCT] / cells[value_ranks.TOTAL])
pool_kinds = [value_ranks.ALL_KINDS, *KINDS]
pool_columns = [*radar_ablations.system_order(set(cells[value_ranks.SCRUBBER]) - {GOLD}), GOLD]


def pool_table(column: str) -> pd.DataFrame:
    table = cells.pivot(index=value_ranks.LABEL, columns=value_ranks.SCRUBBER, values=column)
    return table.reindex(index=[k for k in pool_kinds if k in table.index], columns=pool_columns)


concentration, distinct_per_span = pool_table('top100_share'), pool_table('distinct_per_span')
concentration.to_csv(ABLATION_OUT / f'value_pool_top100_share{OUT_TAG}.csv')
distinct_per_span.to_csv(ABLATION_OUT / f'value_pool_distinct_per_span{OUT_TAG}.csv')
pool_names = {**NAMES, GOLD: value_ranks.GOLD_NAME}
with pd.option_context('display.max_rows', 100, 'display.width', 250):
    display(concentration.rename(columns=pool_names).T.round(3))
    display(distinct_per_span.rename(columns=pool_names).T.round(3))
"""

TOP_MD: Final = """### Top values per system and kind
For four systems -- PII-RADAR (step 7810), the ablation without a profile, causal attention and the left-to-right CE objective
(`TOP_VALUE_SYSTEMS`, those of them in `SYSTEMS`) -- the five most frequent surrogates of every (system, kind) cell and of the pooled cell (`all`), read off the rank frame above: each entry is the value and its share (%) of the cell's replaced spans, the value set in `\\texttt` and made LaTeX-safe by `latex.literal` (whitespace folded, cut at 40 characters, non-Latin runs in a `CJK` environment). Cells under 50 replaced spans are left out, as in the curves. One `booktabs` float, kinds as a multirow index, rows in rank order (the rank itself is not printed), written to `outputs/detection_bench/radar_ablations/value_ranks/value_ranks_top5_radar_abl.tex` (and the long frame to the `.csv` beside it).
"""

TOP: Final = r"""from src.detection_bench.common.latex import CJK_PACKAGE, PAPER_STYLE, latex_table, literal

TOP_VALUES = 5
TOP_VALUE_SYSTEMS = tuple(s for s in (radar_ablations.BASELINE, CONTROL, 'radar_abl_causal', 'radar_abl_left_to_right_ce')
                          if s in SYSTEMS)
# The pooled cells run to tens of thousands of spans, where a top value can hold well under a tenth of a percent.
MIN_SHOWN_PERCENT = 0.1


def percent(share: float) -> str:
    return f'{share * 100:.1f}' if share * 100 >= MIN_SHOWN_PERCENT / 2 else f'<{MIN_SHOWN_PERCENT}'


shown_names = {**NAMES, value_ranks.GOLD: value_ranks.GOLD_NAME}
systems = [*TOP_VALUE_SYSTEMS, value_ranks.GOLD]
top_values = value_ranks.drawn(ranks.frame[(ranks.frame[value_ranks.RANK] <= TOP_VALUES)
                                          & ranks.frame[value_ranks.SCRUBBER].isin(systems)])
# Each entry is the value and its share of the cell's replaced spans; `cell` is the LaTeX-safe twin of `entry`.
top_values = top_values.assign(
    entry=[f'{value} ({share:.1%})' for value, share in
           zip(top_values[value_ranks.VALUE], top_values[value_ranks.SHARE])],
    cell=[rf'{literal(value)} ({percent(share)}\%)' for value, share in
          zip(top_values[value_ranks.VALUE], top_values[value_ranks.SHARE])],
)
top_values.to_csv(ABLATION_OUT / 'value_ranks' / f'value_ranks_top{TOP_VALUES}{OUT_TAG}.csv', index=False)
pieces = []
for kind in [*KINDS, value_ranks.ALL_KINDS]:
    table = (top_values[top_values[value_ranks.LABEL] == kind]
             .pivot(index=value_ranks.RANK, columns=value_ranks.SCRUBBER, values='cell'))
    if table.empty:
        continue
    table = table[[s for s in systems if s in table.columns]].rename(columns=shown_names).fillna('')
    # Rows run in rank order, so the rank itself is left out; the kind is a multirow group head.
    table.index = pd.Index([surrogate_outcomes.kind_name(kind)] * len(table), name='Kind')
    pieces.append(table)
top = pd.concat(pieces)
columns = [shown_names[system] for system in systems if shown_names[system] in top.columns]
top = top.reindex(columns=columns).fillna('')
style = replace(PAPER_STYLE, wide=True, multirow_groups=True, value_align='l')
tex = latex_table(
    top,
    caption=(
        f'The {TOP_VALUES} most frequent surrogates of each verifiable kind, and of every kind pooled '
        f'({surrogate_outcomes.kind_name(value_ranks.ALL_KINDS)}), for PII-RADAR ablations at step 7810. Each cell is the '
        'value and its share of the system\'s replaced spans of that kind.'
    ),
    label='tab:value-ranks-top-radar-abl',
    index_names=['Kind'],
    escape_cells=False,
    style=style,
)
# Non-Latin surrogates (a Japanese tax-ID label, say) sit in `CJK` environments.
tex = f'% \\usepackage{{{CJK_PACKAGE}}}\n{tex}'
path = ABLATION_OUT / 'value_ranks' / f'value_ranks_top{TOP_VALUES}{OUT_TAG}.tex'
path.write_text(tex + '\n')
print(path)
print(tex)
"""

OVERVIEW_MD: Final = """## Overview against PII-RADAR (step 7810)
Every pooled measure of the sections above per system, with its difference to PII-RADAR (step 7810) in percentage points
and whether it lies outside the range of PII-RADAR's steps 7029-8591 (`Outside band`, empty for those three themselves):
a difference inside that range is no evidence of an effect. For the ablation without a profile, *From the profile* and
*Not from the profile* are the chance level of the conditioning section, not a property of the model. The Ground Truth
row has the measures a benchmark has. Written to `outputs/detection_bench/radar_ablations/shape_summary_radar_abl.csv`, and the loss
ablations' long frame to `outputs/detection_bench/radar_ablations/shape_loss_weights_radar_abl.csv`.

**How to read the figures.** The all-ablations figure (`radar_ablations.shares_overview_figure`) draws the pooled
measures for every ablation at once, as horizontal bars: one row per ablation, named once at the left by its table
label, the parameters one group under the other, so they can be compared on one scale; setting colours restart inside
each group so they match that section, and copy 0.1 / edit 0.1 appears in both loss groups.
Each parameter section then draws the parameter's ablations as bars, named by their setting and coloured in the fixed
order of `plot_utils.COLORS_LIST`, against PII-RADAR as lines: the solid magenta line is PII-RADAR (step 7810), the
comparison every ablation is read against, the dashed one PII-RADAR (ours), and the grey band PII-RADAR's steps
7029-8591; the Ground Truth is a dotted red line where it has a value (never on the value pools, which it would
squeeze). Every panel's axis is zoomed to its values, so the bars do not start at 0: read them against the lines. Five
figures (`radar_ablations.shares_figure`): the pooled measures (valid share, the four classes of where the surrogate
comes from, top-100 share, distinct values per span), then per kind the valid share, the share from the profile, the
top-100 share and the distinct values per span. A cell under its span floor is `n/a`; the ablation without a profile is
hatched where it is read against borrowed profiles (its chance level). Under the figures stand the section's rows of
the summary, beside PII-RADAR's and the Ground Truth's. The all-ablations figure goes to `outputs/detection_bench/radar_ablations/`; the
per-parameter figures (PDF and PNG) go to `outputs/detection_bench/radar_ablations/by_parameter/`.
"""

OVERVIEW: Final = r"""SHAPE_METRICS = {
    'valid': 'Valid (verifiable kinds)',
    'from_profile': 'From the profile',
    'unrelated': 'Not from the profile',
    'top100_share': 'Top-100 share',
    'distinct_per_span': 'Distinct / spans',
}
# One row per system (the Ground Truth only where a measure has it), every column a pooled share.
shape_metrics = pd.DataFrame({
    'valid': outcomes.pooled[surrogate_outcomes.VALID],
    'from_profile': radar_checkpoints.conditioning_rows(conditioning_summary, label=radar_conditioning.ALL_KINDS)[
        FROM_PROFILE],
    'unrelated': pooled_conditioning[radar_conditioning.UNRELATED],
    'top100_share': concentration.loc[value_ranks.ALL_KINDS],
    'distinct_per_span': distinct_per_span.loc[value_ranks.ALL_KINDS],
}).astype(float).rename_axis('scrubber')
loss_rows = radar_ablations.loss_weight_series(shape_metrics.reset_index())
loss_rows.to_csv(ABLATION_OUT / f'shape_loss_weights{OUT_TAG}.csv', index=False)
shape_summary = radar_ablations.delta_table(shape_metrics, names=SHAPE_METRICS)
shape_summary.to_csv(ABLATION_OUT / f'shape_summary{OUT_TAG}.csv')
with pd.option_context('display.max_rows', 100, 'display.width', 250, 'display.max_columns', 40):
    display(shape_summary.round(4))
# The pooled panels: the valid share, the four classes of where the surrogate comes from, the two pool measures. The
# Ground Truth's pools sit far from every system's, so it is drawn on the validity panel only.
OVERVIEW_NAMES = {'valid': SHAPE_METRICS['valid'], **{c: radar_conditioning.CATEGORY_NAMES[c] for c in categories},
                  'top100_share': SHAPE_METRICS['top100_share'],
                  'distinct_per_span': SHAPE_METRICS['distinct_per_span']}
overview = pd.concat([shape_metrics[['valid']], pooled_conditioning[categories],
                      shape_metrics[['top100_share', 'distinct_per_span']]], axis=1).astype(float)
overview.loc[GOLD, ['top100_share', 'distinct_per_span']] = float('nan')
CHANCE = dict(hatched=(CONTROL,), hatch_label=CHANCE_LABEL)
# Every per-kind table leaves a cell under the same span floor blank.
UNDER_FLOOR = dict(missing_label=f'n/a: under {surrogate_outcomes.MIN_CELL_SPANS} replaced spans')


def show_parameter(parameter: str) -> None:
    # One parameter's five figures, written and shown, then its rows of the summary beside PII-RADAR's.
    slug = radar_ablations.PARAMETER_SLUGS[parameter]
    figures = {
        f'{slug}_shape{OUT_TAG}': radar_ablations.shares_figure(
            overview, parameter, list(OVERVIEW_NAMES), panel_name=OVERVIEW_NAMES.__getitem__, hatch_panels=categories,
            ncols=4, ylabel='Share', title='replacement shape, pooled over the benchmarks', **CHANCE),
        f'{slug}_validity_by_kind{OUT_TAG}': radar_ablations.shares_figure(
            outcomes.by_kind.T, parameter, [surrogate_outcomes.ALL_KINDS, *KINDS],
            panel_name=surrogate_outcomes.kind_name, ylabel='Valid share',
            title='valid share of the replaced spans, by kind', **UNDER_FLOOR),
        f'{slug}_from_profile_by_kind{OUT_TAG}': radar_ablations.shares_figure(
            from_profile.T, parameter, profile_kinds, panel_name=radar_conditioning.kind_name,
            ylabel='From the profile', title='surrogates from the profile (as written or reformatted), by kind',
            **CHANCE, **UNDER_FLOOR),
        f'{slug}_top100_share_by_kind{OUT_TAG}': radar_ablations.shares_figure(
            concentration.T, parameter, pool_kinds, panel_name=surrogate_outcomes.kind_name,
            references=radar_ablations.RADAR_LINES, ylabel='Top-100 share',
            title='share of the replaced spans held by the 100 most frequent values, by kind', **UNDER_FLOOR),
        f'{slug}_distinct_per_span_by_kind{OUT_TAG}': radar_ablations.shares_figure(
            distinct_per_span.T, parameter, pool_kinds, panel_name=surrogate_outcomes.kind_name,
            references=radar_ablations.RADAR_LINES, ylabel='Distinct / spans',
            title='distinct values per replaced span, by kind', **UNDER_FLOOR),
    }
    print('\n'.join(str(path) for path in mask_coverage_sweep.write_figures(figures, PARAMETER_OUT)))
    for figure in figures.values():
        display(figure)
        plt.close(figure)
    systems = [*radar_ablations.parameter_groups(SYSTEMS)[parameter], *radar_ablations.RADAR_LINES, GOLD]
    with pd.option_context('display.max_rows', 100, 'display.width', 250, 'display.max_columns', 40):
        display(shape_summary.reindex(systems).round(4))
"""

ALL_ABLATIONS_MD: Final = """## All ablations
One figure (`radar_ablations.shares_overview_figure`) with every ablation as a row of horizontal bars, named once at
the left by its table label: the pooled replacement-shape measures (valid share, the four classes of where the
surrogate comes from, top-100 share, distinct values per span). The rows run parameter by parameter, a gap between two;
setting colours restart inside each group so they match that parameter's section, and copy 0.1 / edit 0.1 appears in
both loss groups. The no-profile bar is hatched on the profile columns (its chance level).
Per-kind panels stay in the per-parameter sections. Written to `outputs/detection_bench/radar_ablations/all_shape{OUT_TAG}.{pdf,png}`.
"""

ALL_ABLATIONS: Final = r"""figures = {
    f'all_shape{OUT_TAG}': radar_ablations.shares_overview_figure(
        overview, list(OVERVIEW_NAMES), panel_name=OVERVIEW_NAMES.__getitem__, hatch_panels=categories,
        ncols=4, ylabel='Share', title='replacement shape, pooled over the benchmarks', **CHANCE),
}
print('\n'.join(str(path) for path in mask_coverage_sweep.write_figures(figures, ABLATION_OUT)))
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
# What the shape views add to a parameter's introduction.
SHAPE_NOTES: Final = {
    "PROFILE": " In the profile panels the ablation is read against PII-RADAR (step 7810)'s profiles, so its hatched bar "
    "is a chance level: the floor under every conditioned run.",
    "SPAN_OBJECTIVE": " The objective trains the writer, so it shows here directly.",
    "FRAMES": " The frames feed the writer, so they show here directly.",
}


def parameter_markdown(name: str) -> str:
    """The heading and introduction of the section of the parameter `radar_ablations.<name>`."""
    parameter = getattr(radar_ablations, name)
    return f"## {parameter}\n{radar_ablations.PARAMETER_DESCRIPTIONS[parameter]}{SHAPE_NOTES.get(name, '')}\n"


PARAMETER_CELLS: Final = tuple(
    cell
    for index, name in enumerate(PARAMETER_CONSTANTS)
    for cell in (
        (f"shape-abl-{15 + 2 * index:02d}", MARKDOWN, parameter_markdown(name)),
        (f"shape-abl-{16 + 2 * index:02d}", CODE, f"show_parameter(radar_ablations.{name})\n"),
    )
)

# Cell ids are stable, so a rebuild replaces cells one for one.
CELLS: Final = (
    ("shape-abl-00", CODE, MAGIC),
    ("shape-abl-01", MARKDOWN, INTRO),
    ("shape-abl-02", CODE, CONFIG),
    ("shape-abl-03", CODE, RUNS),
    ("shape-abl-04", MARKDOWN, VALIDITY_MD),
    ("shape-abl-05", CODE, VALIDITY),
    ("shape-abl-06", CODE, VALIDITY_FIGURES),
    ("shape-abl-07", MARKDOWN, CONDITIONING_MD),
    ("shape-abl-08", CODE, CONDITIONING),
    ("shape-abl-09", MARKDOWN, POOLS_MD),
    ("shape-abl-10", CODE, POOLS),
    ("shape-abl-11", MARKDOWN, TOP_MD),
    ("shape-abl-12", CODE, TOP),
    ("shape-abl-13", MARKDOWN, OVERVIEW_MD),
    ("shape-abl-14", CODE, OVERVIEW),
    ("shape-abl-14b", MARKDOWN, ALL_ABLATIONS_MD),
    ("shape-abl-14c", CODE, ALL_ABLATIONS),
    *PARAMETER_CELLS,
)
KERNELSPEC: Final = {"display_name": ".venv", "language": "python", "name": "python3"}

app = typer.Typer(add_completion=False)


def build() -> dict:
    """The notebook as nbformat-4 JSON, every code cell unexecuted."""
    cells = []
    for cell_id, kind, source in CELLS:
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


@app.command()
def main(force: bool = typer.Option(False, help="Replace a notebook that already holds outputs.")) -> None:
    """Write the ablation shape notebook; refuse to overwrite an executed one unless forced."""
    if TARGET.exists() and is_executed(TARGET) and not force:
        sys.exit(f"{TARGET} holds outputs; pass --force to replace it")
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {TARGET} ({len(CELLS)} cells)")


if __name__ == "__main__":
    app()
