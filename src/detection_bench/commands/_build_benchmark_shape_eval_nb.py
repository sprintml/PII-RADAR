"""Build the replacement shape notebook: validity of the rewriters' surrogates, PII-RADAR's profile, value pools."""

import json
from pathlib import Path

TARGET = Path(__file__).resolve().parents[3] / "notebooks/benchmark_shape_eval.ipynb"
MAGIC = """%cd ..
%load_ext autoreload
%autoreload 2
"""
CELLS = [
    ("code", MAGIC),
    (
        "markdown",
        """# Replacement shape evaluation
The rewriters' replacements of the **verifiable** PII kinds only: `structural_checks.VERIFIABLE_KINDS` (e-mail, phone, card number, date of birth, SSN, national ID, tax ID, IPv4, IPv6), the kinds a structural rule can check; names, places, passports and account numbers have none and are out (`KINDS` in the next cell). Rewriters of `FANCY_NAMES`, raw outputs (no copy-threshold gate), pooled over the seven benchmarks. Three questions: is what stands in a replaced span a valid value of its kind; does PII-RADAR write the values of the profile it was conditioned on; how concentrated is each rewriter's pool of values.

`KIND_SCOPE` is the masking notebook's (`notebooks/benchmark_eval.ipynb`) and means the same thing here, so both read one population: `claimed` (default) keeps, per system, the kinds inside the project's `PII_KINDS` taxonomy that the system itself promises (`kind_scope.claimed_scope`) -- OpenPipe claims no IP address, so its IP spans leave every table and figure below rather than counting against it; `pii` keeps the taxonomy for every system alike; `all` keeps every replaced span. The verifiable kinds all lie inside the taxonomy, so `pii` differs from `all` only in the conditioning section. The scope is applied to the span rows (`kind_scope.restrict_spans`) and to the eval caches the value pools are read from (`kind_scope.restrict_results_to_claimed`), which is the same filter the masking tables apply. Exports carry the notebook's own suffix: none under `claimed`, `_pii_types` and `_all_types` under the other two. *Ground Truth* is a benchmark rather than a system and keeps the shared scope under every setting.

The span rows come from one eval-identical pass per scrubbed file (`src/detection_bench/benchmarks/replaced_spans.py`: every replaced span with its document's language, region and locale and, for PII-RADAR, its profile), cached as parquet in `data/detection_bench/eval/benchmarks/replaced_spans/`. A missing table is built here, so execute on the cluster: `NOTEBOOK=notebooks/benchmark_shape_eval.ipynb sbatch bash_scripts/detection_bench/run_benchmark_eval_nb.sbatch` (or build the tables first with `sbatch bash_scripts/detection_bench/extract_replaced_spans.sbatch`).""",
    ),
    (
        "code",
        """from pathlib import Path
import os
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display
from src.detection_bench.benchmarks import eval as bench
from src.detection_bench.benchmarks import kind_scope, radar_conditioning, replaced_spans, structural_checks, surrogate_outcomes
from src.detection_bench.benchmarks.labels import PII_KINDS
from src.detection_bench.benchmarks.registry import EVAL_BENCHMARK_NAMES
from src.detection_bench.common.paths import OUTPUTS_DIR, split_scrubbed_stem
from src.detection_bench.common.plot_utils import FANCY_NAMES, FIGURE_WIDTH_ICLR_IN, setup_matplotlib
from src.detection_bench.common.scrubber_names import is_rewrite_scrubber
setup_matplotlib()
# Larger type than the paper default (9 pt text, 8 pt labels, 7 pt ticks), on screen and in the exported figures.
FONT_SCALE = 1.8
plt.rcParams.update({key: plt.rcParams[key] * FONT_SCALE for key in (
    'font.size', 'axes.titlesize', 'axes.labelsize', 'legend.fontsize', 'xtick.labelsize', 'ytick.labelsize')})
plt.rcParams['figure.dpi'] = 100
# The tight bounding box of a saved figure is measured at this screen resolution while the PNG is drawn at 300 dpi,
# where text runs slightly longer; without a pad the longest rotated labels lose their first letters.
plt.rcParams['savefig.pad_inches'] = 0.05
WORKERS = int(os.environ.get('BENCHMARK_EVAL_WORKERS', '4'))
KIND_SCOPE = 'claimed'  # 'claimed' | 'pii' | 'all', as in notebooks/benchmark_eval.ipynb
if KIND_SCOPE not in ('pii', 'claimed', 'all'):
    raise ValueError(f'Unknown KIND_SCOPE {KIND_SCOPE!r}')
OUT_TAG = {'pii': '_pii_types', 'claimed': '', 'all': '_all_types'}[KIND_SCOPE]
SCOPE_KINDS = None if KIND_SCOPE == 'all' else frozenset(PII_KINDS)
PER_SCRUBBER = KIND_SCOPE == 'claimed'
KINDS = structural_checks.VERIFIABLE_KINDS if SCOPE_KINDS is None else tuple(
    kind for kind in structural_checks.VERIFIABLE_KINDS if kind in SCOPE_KINDS)
# The systems shown, in FANCY_NAMES order; Ground Truth is added by each figure on its own.
SHOWN_SCRUBBERS = ('openpipe_radar', 'privasis_cleaner_replace', 'privasis_cleaner_4b_replace', 'anonymizer_4b',
                   'pii_radar')
SCRUBBERS = [s for s in FANCY_NAMES if is_rewrite_scrubber(s) and s in SHOWN_SCRUBBERS]
if missing := sorted(set(SHOWN_SCRUBBERS) - set(SCRUBBERS)):
    raise ValueError(f'Not registered rewriters in FANCY_NAMES: {missing}')
NAMES = {**FANCY_NAMES, 'pii_radar': 'PII-RADAR (ours)'}
SCOPES = {s: sorted(kind_scope.claimed_scope(s, SCOPE_KINDS)) if PER_SCRUBBER else 'ALL' if SCOPE_KINDS is None
          else sorted(SCOPE_KINDS) for s in SCRUBBERS}
paths = sorted(p for p in bench.benchmark_files() if split_scrubbed_stem(p)[1] in SCRUBBERS)
rewriter_paths = [p for p in paths if bench.is_complete(p)]
print('Incomplete runs:', [str(p) for p in paths if p not in rewriter_paths])
print('Rewriters:', ', '.join(NAMES[s] for s in SCRUBBERS))
print('Kinds:', ', '.join(KINDS))
print(f'Category scope: {KIND_SCOPE}' + (' (claimed kinds below)' if PER_SCRUBBER else
      ' (project PII taxonomy)' if SCOPE_KINDS is not None else ' (every gold label)'))
display(pd.DataFrame([dict(scrubber=s, verifiable_kinds=', '.join(k for k in KINDS if SCOPES[s] == 'ALL' or k in SCOPES[s]),
                           kinds=SCOPES[s]) for s in SCRUBBERS]))""",
    ),
    (
        "markdown",
        """## What stands in the replaced spans
Every gold span of a verifiable kind a rewriter replaced (a placeholder or a regenerated value stands there; kept, deleted and ambiguous spans are not replacements) falls in one of three categories, in precedence order: **Placeholder** (`shapes.PLACEHOLDER_RE`: `anonymized_email_001`, `[Name]`, `@example.com`); **Invalid** (a shape problem: the kind's shape regex rejects the surrogate, or the kind's structural rule does); otherwise **Valid**. The rules (`src/detection_bench/benchmarks/structural_checks.py`, which holds the full inventory) ask how a value is **written**, never whether it could have been **issued**: no checksum (no Luhn, no national check digits), no numbering plan, no card network prefix, no SSA range. A surrogate outside an allocated block is a good surrogate, and the benchmarks' own synthetic values fail those tests as often as any rewriter does -- ground-truth phone validity rose from 0.73 to 0.98 when the numbering plan came out.

- e-mail: a dot-atom address whose host ends in a suffix of the Public Suffix List; `[at]` / `(dot)` spellings count;
- phone: 8 to 15 digits before any extension and not all zeros, outside the NANP range reserved for fiction (555-0100..0199), which announces itself as unreal; no country is consulted, since the digit count is the same everywhere;
- card number: 13 to 19 digits in a standard grouping (one separator kind, 4-4-4-4 with a possibly short last group, or the Amex 4-6-5);
- date of birth: a real calendar day, an age of 0 to 120 on the data universe date;
- SSN: a three-two-four number with one consistent separator (`123-45-6789`, `123 45 6789`, `123456789`), or, in the slot of an identity of a country other than the US (PII-RADAR's profile region, the document's region, locale or language), that country's national ID, checked like one: PII-RADAR's profiles carry a national ID and no SSN, and pii-masking-300k's own SSN slots hold other countries' social numbers (the Swiss AHV, the French NIR);
- national and tax ID: an identifier of plausible length with enough digits;
- IPv4 / IPv6: an address of either version in either slot, private and other special-purpose blocks included (only the form is checked, not whether it routes): pii-masking-300k labels every IP address IPv4, its IPv6 addresses included, and an address of the other version is still an IP address.

*Ground Truth* is the benchmarks' own values under the same rules. The pooled columns mix the kinds in each system's proportions, so read them with the per-kind panels. Tables, LaTeX (`tab:replacement-outcomes`, `tab:replacement-validity`) and figures in `outputs/detection_bench/surrogate_outcomes/`; the table after the figures names the rules the other surrogates break, top three per cell, and the last one splits each system's valid share of the SSN and IP slots into a value of the slot's kind (`valid`) and the alternative the slot takes (`as_national_id`: a non-US identity's national ID; `as_other_version`: an address of the other IP version).""",
    ),
    (
        "code",
        """replaced = replaced_spans.load_many(rewriter_paths, workers=WORKERS)
gold = replaced_spans.load_gold(EVAL_BENCHMARK_NAMES)
spans = kind_scope.restrict_spans(replaced.spans, SCOPE_KINDS, per_scrubber=PER_SCRUBBER)
print(f'Replaced spans: {len(replaced.spans):,} loaded, {len(spans):,} inside the {KIND_SCOPE} scope')
outcomes = surrogate_outcomes.build(spans, gold, kinds=KINDS, order=SCRUBBERS, names=NAMES,
                                    highlight='pii_radar',
                                    claimed={s: kind_scope.claimed_scope(s, SCOPE_KINDS) for s in SCRUBBERS}
                                    if PER_SCRUBBER else None)
print('\\n'.join(str(path) for path in surrogate_outcomes.write(
    outcomes, OUTPUTS_DIR / 'surrogate_outcomes', stem=f'replacement_outcomes{OUT_TAG}')))
display(outcomes.pooled.round(3))
""",
    ),
    (
        "code",
        """RADAR = ("pii_radar",)
display(outcomes.by_kind[list(RADAR)].round(3))
for figure in (outcomes.bars, outcomes.legend, *outcomes.kind_bars.values()):
    display(figure)
    plt.close(
        figure
    )  # shown once: the inline backend would draw every still-open figure again
display(outcomes.reasons.round(3))
display(outcomes.accepted.round(3))""",
    ),
    (
        "markdown",
        """## Does PII-RADAR write its profile's values
PII-RADAR samples a target profile per document and rewrites the replaced gold spans from it. Each surrogate is compared with that profile's value for the span's kind (derived forms included: a full name from the given and last name, a username from the e-mail's local part): as written, then normalized (a date is read in the document's language or without one), then as a near copy (normalized Levenshtein distance at most 0.3 on a value of at least four characters, never for dates); a surrogate that matches none of these is swept against the profile's other fields. The bars have four classes: **Profile value, as written**, **Profile value, reformatted** (normalized matches and near copies), **Another profile field**, and **Not from the profile**. Only replaced spans count (kept, deleted and ambiguous spans are out), of the kinds the profile has a field for inside the notebook's kind scope.

**Addresses are left out** (`radar_conditioning.EXCLUDED_KINDS`): the benchmarks cut an address span differently -- the house number and the street (Nemotron-PII, SPY), the whole postal address inside a phrase (Privasis-Zero, REDACT), a unit designator such as `Townhouse 612` (pii-masking-300k) -- and PII-RADAR rewrites an address piece by piece, so a whole-span comparison reads its partial copies as not from the profile. Street, city and postcode are read where a benchmark labels them.

The first figure is per kind, the second per benchmark. The tables, the span-level matches, the LaTeX floats (`tab:radar-conditioning`, `tab:radar-conditioning-benchmark`, `tab:radar-conditioning-benchmark-kind`) and the figures are written to `outputs/detection_bench/radar_conditioning/`; rules in `src/detection_bench/benchmarks/radar_conditioning.py`.""",
    ),
    (
        "code",
        """replaced_spans.SCRUBBER""",
    ),
    (
        "code",
        """# Each rewriter's check is kept for the provenance cell below.
conditionings = {}
for scrubber in [s for s in SCRUBBERS if s in set(replaced.profiles[replaced_spans.SCRUBBER])]:
    print(scrubber)
    scope = kind_scope.claimed_scope(scrubber, SCOPE_KINDS) if PER_SCRUBBER else SCOPE_KINDS
    kinds = tuple(k for k in radar_conditioning.PROFILE_KINDS if scope is None or k in scope)
    conditioning = radar_conditioning.build(spans, replaced.profiles, scrubber=scrubber, kinds=kinds,
                                            benchmarks=EVAL_BENCHMARK_NAMES, name=NAMES[scrubber],
                                            workers=WORKERS, cache_dir=replaced_spans.CACHE_DIR / 'conditioning',
                                            merge_near_copies=True,
                                            # The text is FONT_SCALE times paper size, so the figure is too.
                                            figure_width_in=FIGURE_WIDTH_ICLR_IN * FONT_SCALE)
    conditionings[scrubber] = conditioning
    radar_conditioning.write(conditioning, OUTPUTS_DIR / 'radar_conditioning',
                             stem=f'radar_conditioning_{scrubber}{OUT_TAG}')
    display(conditioning.figure, conditioning.benchmark_figure)
    plt.close('all')""",
    ),
    (
        "markdown",
        """### Where the values not from the profile come from
Every span the figures above draw red (**Not from the profile**) is taken apart by `src/detection_bench/benchmarks/radar_provenance.py`, in two readings.

**What the surrogate is made of.** Its letters and digits (case and Latin diacritics folded) are tiled by the longest pieces of three characters or more it shares with the profile's value for the kind, with the profile's other fields (the ISO region included) and with the original gold value. The tiling decides one class:

- *Profile has no such field*: there was nothing to copy;
- the profile value *repeated*, next to *part of the original*, or next to *other fields*;
- *part of the original, edited*: part of the original, not the whole value;
- a *piece of the profile value*: PII-RADAR's decoder stopping at a token boundary, `Anders` for `Andersson`;
- the profile value *garbled* past the near-copy distance; for a date, the profile's year with another day or month;
- a *piece or code of another field*: `CL` for the profile's state Castilla - Leon, in a slot a benchmark labels as a state;
- otherwise *not traceable*.

The first two figures group the nine classes into six families. They are drawn in % of every replaced span, so each column is as tall as the red segment above; the first table splits each kind's red spans into the nine classes.

**How PII-RADAR's own edit lined up with the gold span**, read off its `radar_replacements` ledger: the edit was the span, wider than it (the replacement covers neighbouring text), or inside it (part of the original was never edited); compared with every other replaced span.

The tables after that are:

- the benchmark source labels with the most red spans; Nemotron-PII's CITY is a city, a state or a county, all read against the profile's city;
- the red spans by their distance to the nearest profile value (the near-copy cut is 0.3);
- two checks that the values come from neither another document's profile nor another gold value of the same document. Dates, names and cities match some other profile by chance, from pools that large;
- examples.

**Sex and gender are left out** (`radar_provenance.EXCLUDED_KINDS`): a value of a few letters shares most of its characters with any other spelling of either sex, so translations and abbreviations of the original (`Femenino`, `Fem`) would read as kept or garbled values. The classes are heuristic, a reading aid rather than a metric. The ledgers and source labels are read once per scrubbed file and cached in `data/detection_bench/eval/benchmarks/replaced_spans/provenance/`; tables and figures go to `outputs/detection_bench/radar_conditioning/radar_provenance_*`.""",
    ),
    (
        "code",
        """from src.detection_bench.benchmarks import radar_provenance
for scrubber, conditioning in conditionings.items():
    documents = radar_provenance.load_documents(
        [p for p in rewriter_paths if split_scrubbed_stem(p)[1] == scrubber], workers=WORKERS)
    provenance = radar_provenance.build(conditioning, replaced.profiles, documents, benchmarks=EVAL_BENCHMARK_NAMES)
    print('\\n'.join(str(path) for path in radar_provenance.write(
        provenance, OUTPUTS_DIR / 'radar_conditioning', stem=f'radar_provenance_{scrubber}{OUT_TAG}')))
    display(provenance.figure, provenance.benchmark_figure)
    plt.close('all')
    display(radar_provenance.cells(provenance.by_kind, name=radar_conditioning.kind_name))
    display(radar_provenance.cells(provenance.by_benchmark, name=radar_conditioning.benchmark_name))
    display(provenance.edits.round(3))
    display(provenance.source_labels.round(3))
    display(provenance.distances.round(3))
    display(provenance.cross_checks)
    with pd.option_context('display.max_rows', 500, 'display.max_colwidth', 60):
        display(provenance.examples)""",
    ),
    (
        "markdown",
        """## How concentrated each value pool is
The rank-frequency curve of the surrogates of the verifiable kinds, pooled over the seven benchmarks and read from the span-eval caches: per (system, kind) every value the rewriter put in the kind's replaced spans is ranked by the spans it stands in, and rank *k* is drawn on log-log axes against its share of the cell's replaced spans (first figure) and against the running share of the first *k* values (second figure); the last two figures pool every kind's values into one panel. A pool drawn from a large population is close to a straight Zipf line; a pool of a few stock values has a high flat head and falls off a cliff once its values are exhausted. *Ground Truth* is the benchmarks' own values ranked the same way. Only the first 100 ranks are drawn, and a cell needs 50 replaced spans before its curve appears. The cell first checks the replaced-span tables above against these caches (the same pass, so no cell may disagree) and stops on a stale cache -- a system scored before it was registered as a rewriter has no surrogates there and would silently drop out of the curves. Frames and figures in `outputs/detection_bench/value_ranks_verifiable/`, rules in `src/detection_bench/benchmarks/value_ranks.py`.""",
    ),
    (
        "code",
        """from src.detection_bench.benchmarks import value_ranks, variety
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
ranks = value_ranks.build(span_results, gold_by_benchmark, kinds=KINDS, order=SCRUBBERS, names=NAMES,
                          top=value_ranks.TOP_RANKS, figure_width_in=FIGURE_WIDTH_ICLR_IN * FONT_SCALE)
print('\\n'.join(str(path) for path in value_ranks.write(ranks, OUTPUTS_DIR / 'value_ranks_verifiable',
                                                        stem=f'value_ranks{OUT_TAG}')))
display(ranks.cells.round(4))
for figure in (ranks.density, ranks.cumulative, ranks.pooled, ranks.pooled_cumulative):
    display(figure)
    plt.close(figure)""",
    ),
    (
        "markdown",
        """### Top values per rewriter and kind
The five most frequent surrogates of every (system, kind) cell and of the pooled cell (`all`), read off the rank frame above: each entry is the value and its share (%) of the cell's replaced spans, the value set in `\\texttt` and made LaTeX-safe by `latex.literal` (whitespace folded, cut at 40 characters, non-Latin runs in a `CJK` environment). Cells under 50 replaced spans are left out, as in the curves. One `booktabs` float, kinds as a multirow index, rows in rank order (the rank itself is not printed), written to `outputs/detection_bench/value_ranks_verifiable/value_ranks_top5.tex` (and the long frame to the `.csv` beside it).""",
    ),
    (
        "code",
        """from dataclasses import replace

from src.detection_bench.common.latex import CJK_PACKAGE, PAPER_STYLE, latex_table, literal

TOP_VALUES = 5
# The pooled cells run to tens of thousands of spans, where a top value can hold well under a tenth of a percent.
MIN_SHOWN_PERCENT = 0.1


def percent(share: float) -> str:
    return f'{share * 100:.1f}' if share * 100 >= MIN_SHOWN_PERCENT / 2 else f'<{MIN_SHOWN_PERCENT}'


shown_names = {**FANCY_NAMES, 'pii_radar': 'PII-RADAR (ours)', value_ranks.GOLD: value_ranks.GOLD_NAME}
systems = [*SCRUBBERS, value_ranks.GOLD]
top_values = value_ranks.drawn(ranks.frame[ranks.frame[value_ranks.RANK] <= TOP_VALUES])
# Each entry is the value and its share of the cell's replaced spans; `cell` is the LaTeX-safe twin of `entry`.
top_values = top_values.assign(
    entry=[f'{value} ({share:.1%})' for value, share in
           zip(top_values[value_ranks.VALUE], top_values[value_ranks.SHARE])],
    cell=[rf'{literal(value)} ({percent(share)}\\%)' for value, share in
          zip(top_values[value_ranks.VALUE], top_values[value_ranks.SHARE])],
)
top_values.to_csv(OUTPUTS_DIR / 'value_ranks_verifiable' / f'value_ranks_top{TOP_VALUES}{OUT_TAG}.csv', index=False)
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
        f'({surrogate_outcomes.kind_name(value_ranks.ALL_KINDS)}). Each cell is the value and its share of the '
        'system\\'s replaced spans of that kind.'
    ),
    label='tab:value-ranks-top',
    index_names=['Kind'],
    escape_cells=False,
    style=style,
)
# Non-Latin surrogates (a Japanese tax-ID label, say) sit in `CJK` environments.
tex = f'% \\\\usepackage{{{CJK_PACKAGE}}}\\n{tex}'
path = OUTPUTS_DIR / 'value_ranks_verifiable' / f'value_ranks_top{TOP_VALUES}{OUT_TAG}.tex'
path.write_text(tex + '\\n')
print(path)
print(tex)""",
    ),
]


def build():
    """The shape notebook, cell ids `shape-00` ... in order, no outputs."""
    cells = []
    for i, (kind, source) in enumerate(CELLS):
        cell = {
            "cell_type": kind,
            "id": f"shape-{i:02d}",
            "metadata": {},
            "source": source.splitlines(keepends=True),
        }
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python"},
    }
    return {"cells": cells, "metadata": metadata, "nbformat": 4, "nbformat_minor": 5}


def main():
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {TARGET}")


if __name__ == "__main__":
    main()
