"""Build notebooks/masking_precision_diagnosis.ipynb: where RADAR's masking precision goes.

    uv run --with nbformat python -m src.detection_bench.commands._build_masking_precision_nb

The cells live here (`CELLS`); edit them here, not in the notebook. The notebook reads the frames of
`src.detection_bench.commands.diagnose_masking_precision run` (tables and figures: `src/detection_bench/benchmarks/precision_diagnosis_report.py`).
"""

import json
from pathlib import Path

TARGET = Path(__file__).resolve().parents[3] / "notebooks/masking_precision_diagnosis.ipynb"

INTRO = """# Where RADAR's masking precision goes

`benchmark_eval.ipynb` reads RADAR (`pii_radar`) on its source gate at copy threshold 0.95 and gives it the
weakest precision of the strong systems on the complete-gold benchmarks: span 0.715 / token 0.788 pooled (Piiranha
.935 / .941, OpenPipe .926 / .917, OPF .860 / .796). This notebook takes the false positives behind those two
numbers apart and tests four suspicions: single tokens, distance from gold, whitespace, and gold span borders at the
beginning and the end.

**Units, exactly as `mask_coverage.record_counts` scores them.** A *span false positive* is a maximal run of selected
substantive characters (letters, digits, marks) outside every gold span -- runs bridge punctuation and whitespace and
break at gold or at a copied substantive character -- that touches a lexical token without gold. A *token false
positive* is a selected ICU lexical token without gold. A run whose characters all sit inside gold-bearing tokens
(`Smith|'s`) is *absorbed*: real spill that costs nothing. Span precision pits the gold spans the selection touches
against the runs, token precision the selected gold-bearing tokens against the selected clean ones.

**Provenance.** `src.detection_bench.commands.diagnose_masking_precision run` (`bash_scripts/detection_bench/diagnose_masking_precision.sbatch`) re-derives the gate
selection at copy thresholds 0.95, 0.7 and 0.5 with `selection.reconstruct`, under the notebook's claimed scope and own
evidence, on Nemotron, 300k and REDACT (SPY and Privasis annotate one person per document, so their precision measures
the annotation). Every document of every threshold is checked against the mask-coverage cache row the masking table
was built from, and the totals against the cache summaries: the frames below explain exactly the table's false
positives. `check-gate-offsets` re-tokenises every document with the export's tokenizer to verify the stored gate
offsets.

**Facts per run** (`src/detection_bench/benchmarks/precision_diagnosis.py`): how many lexical tokens it touches and whether it covers
them whole (or a prefix / suffix / middle of one), what stops it on each side -- gold (selected or not), an ignored
annotation (an unclaimed kind or a retired span; selected or not), copied text, the document edge -- and across which
separator, its distance in lexical tokens to the nearest gold token, whether it lies in the part of an annotation
`gold_anchor` cut off (raw vs scored borders), its slot (line start, after a colon or a speaker, inside brackets, a key
or field label), whether its word is annotated elsewhere in the benchmark, and the gate's lowest P(copy) over it.

**Causes**, in priority order (a run takes the first that applies), from `precision_diagnosis_report.CAUSES`:
anchoring trim, gold border, out-of-scope border, gender / age word, field label / markup, number, annotated as gold
elsewhere, annotated out of scope elsewhere, other word. *Remove-one gains* take one cause out at a time.

Rerun: `sbatch bash_scripts/detection_bench/diagnose_masking_precision.sbatch` (~5 min, CPU), then
`NOTEBOOK=notebooks/masking_precision_diagnosis.ipynb sbatch bash_scripts/detection_bench/run_benchmark_eval_nb.sbatch`; rebuild this notebook
with `uv run --with nbformat python -m src.detection_bench.commands._build_masking_precision_nb`."""

CONFIG = """import os
from pathlib import Path

# The diagnosis explains the paper's detection tables, which count every gold word.
os.environ['BENCHMARK_EVAL_GENERIC_WORDS'] = 'count'

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from src.detection_bench.benchmarks import precision_diagnosis as diag
from src.detection_bench.benchmarks import precision_diagnosis_report as rep
from src.detection_bench.common.paths import BENCHMARK_EVAL_DIR, OUTPUTS_DIR
from src.detection_bench.common.plot_utils import setup_seaborn

DIAGNOSIS_DIR = BENCHMARK_EVAL_DIR / 'precision_diagnosis'  # a smoke run writes limit<N>/ below it
OUT = OUTPUTS_DIR / 'masking_precision_diagnosis'
MAIN_THRESHOLD = 0.95  # what benchmark_eval.ipynb reads
OUT.mkdir(parents=True, exist_ok=True)
pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 60)
pd.set_option('display.max_colwidth', 220)
setup_seaborn()
plt.rcParams['figure.dpi'] = 100

frames = rep.load(DIAGNOSIS_DIR)
manifest = frames.manifest
THRESHOLDS = sorted(manifest['thresholds'], reverse=True)
runs = frames.runs[frames.runs.counted].copy()  # the span false positives
absorbed = frames.runs[~frames.runs.counted]
runs['run_shape'] = rep.shapes(runs)
runs['cause'] = rep.causes(runs, frames.annotations)
runs['distance_group'] = runs.gold_distance.map(
    lambda d: rep.DISTANCE_GROUPS[diag.distance_bucket(None if pd.isna(d) else int(d))])
main = runs[runs.threshold.eq(MAIN_THRESHOLD)]
spans = frames.spans
print(f"{manifest['system']} at copy thresholds {THRESHOLDS}, limit {manifest['limit']}; "
      f"documents checked against the scorer: {manifest['checked']}; unavailable: {manifest['unavailable']}")
display(pd.DataFrame({rep.name(b): dict(lines=s['lines'], **{f'reference@{t}': r for t, r in s['reference'].items()})
                      for b, s in manifest['sources'].items()}).T)"""

OVERVIEW_MD = """## Where the precision goes
Per benchmark and threshold: the four counts, both precisions (they reproduce the masking table's micro cells and the
copy-threshold sweep), false-positive tokens per false-positive run, span false positives per 1,000 documents, the
share of false-positive runs in documents without in-scope gold, and the share of all span false positives held by the
worst 1 % / 10 % of documents. Then the false positives by document format and language at 0.95."""

OVERVIEW = """overview = rep.overview(frames.documents, frames.runs)
display(overview.round(3))
overview.to_csv(OUT / 'overview.csv', index=False)
docs = frames.documents[frames.documents.threshold.eq(MAIN_THRESHOLD)]
for column in ('meta_format', 'language'):
    grouped = (docs.assign(documents=1).groupby(['benchmark', column], dropna=False)[['documents', *rep.COUNTS]]
               .sum().reset_index())
    grouped = rep.add_precision(grouped)
    grouped['span_fp_per_1k_docs'] = 1000 * grouped.span_fp / grouped.documents
    grouped['share_of_span_fp'] = grouped.span_fp / grouped.groupby('benchmark').span_fp.transform('sum')
    grouped['benchmark'] = grouped.benchmark.map(rep.name)
    shown = grouped[grouped.documents.ge(100)].sort_values(['benchmark', 'span_fp'], ascending=[True, False])
    print(f'By {column} (groups of >= 100 documents, largest false-positive count first):')
    display(shown.groupby('benchmark').head(8).round(3))"""

SINGLE_MD = """## Hypothesis 1: single tokens
The shape of every false-positive run: one whole word, part of one word, or several words; where a part sits in its
word; and how often one word holds several runs. The gate decides per model piece (Qwen splits digits one by one), so
it can select `50` of `$50,000` or several pieces of one identifier, and every piece is one span false positive.
Two counterfactuals at the end: the selection widened to whole lexical tokens (fragments of one word merge into one
run), and every one-word run removed (a token false positive goes only when all its runs go)."""

SINGLE = """display(pd.concat({t: rep.share_table(runs[runs.threshold.eq(t)], 'run_shape', rep.SHAPES)
                   for t in THRESHOLDS}, names=['threshold']).round(3))
print('Where a part-of-one-word run sits in its word:')
display(rep.share_table(main[main.run_shape.eq(rep.WORD_PART)], 'position', (diag.PREFIX, diag.SUFFIX, diag.MIDDLE)).round(3))
print('Share of false-positive runs in a word holding more than one of them:')
display(main.assign(split=main.runs_in_word.gt(1)).groupby(main.benchmark.map(rep.name))['split'].mean().round(3))
one_word = pd.Series(pd.Categorical(np.where(main.run_shape.eq(rep.MULTI_WORD), 'several words', 'one word'),
                                    categories=['one word', 'several words']), index=main.index)
without_one_word = rep.removal_gains(frames.documents, runs, frames.tokens, one_word, MAIN_THRESHOLD)
counterfactual = rep.counterfactuals(frames.documents)
print(f'At {MAIN_THRESHOLD}: as scored, widened to whole words, and without one-word runs:')
display(counterfactual[counterfactual.threshold.eq(MAIN_THRESHOLD)]
        .merge(without_one_word[without_one_word.removed.eq('one word')]
               [['benchmark', 'span_p', 'token_p']].rename(columns=lambda c: c.replace('_p', '_p_no_one_word')),
               on='benchmark')
        [['benchmark', 'span_p', 'widened_span_p', 'span_p_no_one_word', 'token_p', 'widened_token_p',
          'token_p_no_one_word', 'span_fp', 'widened_span_fp']].round(3))"""

DISTANCE_MD = """## Hypothesis 2: distance from gold
Distance is the number of lexical tokens strictly between the run and the nearest gold-bearing token (0 = a direct
neighbour). The table splits the false-positive runs by distance at each threshold; the figure normalises by
opportunity: for every clean token of the benchmark, the share the gate selects at each distance (top) and the gate's
mean P(copy) there (bottom). A gate that leaks from PII into its context shows a curve that falls with distance."""

DISTANCE = """display(pd.concat({t: rep.share_table(runs[runs.threshold.eq(t)], 'distance_group', rep.DISTANCE_GROUP_ORDER)
                   for t in THRESHOLDS}, names=['threshold']).round(3))
print('Adjacent runs (distance 0): on which side of the gold they sit:')
display(rep.share_table(main[main.gold_distance.eq(0)], 'gold_side', ('left', 'right', 'both')).round(3))
curves = rep.selection_by_distance(frames.distance, THRESHOLDS)
curves.to_csv(OUT / 'selection_by_distance.csv', index=False)
figure = rep.plot_selection_by_distance(curves)
figure.savefig(OUT / 'selection_by_distance.pdf', bbox_inches='tight')
display(figure)
plt.close(figure)
print(f'Share of clean tokens selected at {MAIN_THRESHOLD} by distance:')
display(curves[curves.threshold.eq(MAIN_THRESHOLD)].pivot(index='bucket', columns='benchmark', values='selected_share')
        .round(4))"""

WHITESPACE_MD = """## Hypothesis 3: whitespace and offsets
The scorer skips whitespace and punctuation and runs bridge them, so whitespace can only hurt through offsets: a gate
offset shifted against the text would select the characters next to the PII. Three checks: every stored gate triple is
a real token of the piece the scrub run cut (`check-gate-offsets`); a run never abuts a gold character the selection
missed (`gold_unselected`, the shift signature); and which separator lies between gold and the runs touching it
(`none` = glued to the value, as in CJK or Korean particles)."""

WHITESPACE = """if frames.gate_offsets:
    display(pd.DataFrame({rep.name(b): {k: v for k, v in r.items() if k != 'examples'}
                          for b, r in frames.gate_offsets['report'].items()}).T)
abutting = runs.assign(shifted=runs.left_break.eq(diag.GOLD_UNSELECTED) | runs.right_break.eq(diag.GOLD_UNSELECTED))
print('False-positive runs abutting an unselected gold character:')
display(abutting.groupby(['threshold', abutting.benchmark.map(rep.name)])['shifted'].agg(['sum', 'mean']).round(4))
print('Gold spans with an abutting run that leaves them unselected on that side (left_shift / right_shift):')
display(spans.groupby(['threshold', spans.benchmark.map(rep.name)])[['left_shift', 'right_shift']].sum())
separators = (diag.SEP_NONE, diag.SEP_INWORD, diag.SEP_PUNCT, diag.SEP_SPACE, diag.SEP_NEWLINE)
for side in ('left', 'right'):
    touching = main[main[f'{side}_break'].isin(diag.GOLD_BREAKS)]
    print(f'Runs touching gold on their {side}: separator between them and the gold')
    display(rep.share_table(touching, f'{side}_sep', separators).round(3))
main_spans = spans[spans.threshold.eq(MAIN_THRESHOLD)]
print('Gold values with outer whitespace:', int(main_spans.value_edge_space.sum()),
      '| with a line break:', int(main_spans.value_newline.sum()))
print('Absorbed runs (selected outside gold inside a gold-bearing word, no cost):')
display(absorbed.groupby(['threshold', absorbed.benchmark.map(rep.name)]).size().unstack())"""

BORDERS_MD = """## Hypothesis 4: gold span borders, beginning and end
Per gold label at 0.95: the share of gold spans the selection touches, and among those the share whose selection spills
into the clean word right before (left) or after (right) the span, plus how often the part `gold_anchor` cut off the
annotation (an honorific, a unit, a label word) is selected on that side. Then the neighbour words the spills select,
the false-positive runs lying inside the raw annotation, and precision with the annotations' raw borders."""

BORDERS = """borders = rep.border_table(spans, MAIN_THRESHOLD)
borders.to_csv(OUT / 'gold_borders.csv', index=False)
display(borders[borders.spans.ge(200)].round(3))
selected = main_spans[main_spans.selected]
for side in ('left', 'right'):
    spilled = selected[selected[f'{side}_spill']]
    print(f'Most frequent {side} neighbours selected with the gold span (label: word):')
    display(rep.top_strings(spilled.assign(neighbour=spilled.label + ': ' + spilled[f'{side}_token'].fillna('').str.casefold()),
                            'neighbour', 15))
print('False-positive runs inside the part of an annotation the anchoring cut off:')
display(rep.share_table(main.assign(raw_trim=main.raw_trim.fillna('none')), 'raw_trim', ('left', 'right', 'none')).round(4))
display(main[main.raw_trim.notna()].groupby([main.benchmark.map(rep.name), 'raw_status', 'raw_label']).size()
        .sort_values(ascending=False).head(15))
counterfactual.to_csv(OUT / 'counterfactuals.csv', index=False)
print('Precision as scored, with the raw (pre-anchoring) borders, and with whole-word widening:')
display(counterfactual.round(4))"""

CAUSES_MD = """## What the false positives are
Every false-positive run at 0.95 gets the first cause that applies (definitions below the first table), crossed with
its shape; then the most frequent words per cause and benchmark, and for the runs annotated elsewhere, under which
labels."""

CAUSES = """display(rep.share_table(main, 'cause', rep.CAUSES).round(3))
display(pd.DataFrame({'cause': list(rep.CAUSE_NOTES), 'definition': list(rep.CAUSE_NOTES.values())}))
print('Cause x shape, share of all false-positive runs at the main threshold (three benchmarks pooled):')
display(pd.crosstab(main.cause, main.run_shape, normalize='all').round(3))
rep.share_table(main, 'cause', rep.CAUSES).to_csv(OUT / 'causes.csv')
for cause in rep.CAUSES:
    part = main[main.cause.eq(cause)]
    if not part.empty:
        print(f'{cause}: {rep.CAUSE_NOTES[cause]} ({len(part):,} runs)')
        display(rep.top_strings(part, 'word_key', 12))
elsewhere = rep.annotated_elsewhere(main, frames.annotations)
labelled = main.assign(**elsewhere)
for column in ('elsewhere_gold', 'elsewhere_other'):
    print(f'Labels of the runs with {column}:')
    hit = labelled[labelled[column]]
    display(hit.groupby([hit.benchmark.map(rep.name), 'elsewhere_label']).size().sort_values(ascending=False).head(12))"""

THRESHOLD_MD = """## Threshold: what 0.95 adds
False-positive runs per cause at each threshold, how the 0.95 false positives spread over the gate's confidence bands
(a run at 0.95 with lowest P(copy) >= 0.7 is not selected at 0.7), and the lowest P(copy) of the false-positive runs
against that of the selected gold spans."""

THRESHOLD = """display(pd.crosstab([runs.benchmark.map(rep.name), runs.cause], runs.threshold).rename_axis(columns='threshold'))
bands = pd.cut(main.min_p, [0, 0.5, 0.7, MAIN_THRESHOLD], right=False, labels=['< 0.5', '0.5-0.7', f'0.7-{MAIN_THRESHOLD}'])
print(f'False-positive runs at {MAIN_THRESHOLD} by the lowest P(copy) over the run (>= 0.7: not selected at 0.7):')
display(pd.crosstab(main.benchmark.map(rep.name), bands, normalize='index', margins=True).round(3))
display(pd.crosstab([main.benchmark.map(rep.name), main.cause], bands, normalize='index').round(3))
selected_spans = spans[spans.selected & spans.threshold.eq(MAIN_THRESHOLD)]
print('Selected gold spans by the same bands:')
display(pd.crosstab(selected_spans.benchmark.map(rep.name),
                    pd.cut(selected_spans.min_p, [0, 0.5, 0.7, MAIN_THRESHOLD], right=False,
                           labels=['< 0.5', '0.5-0.7', f'0.7-{MAIN_THRESHOLD}']),
                    normalize='index', margins=True).round(3))
figure = rep.plot_copy_probability(runs, spans, MAIN_THRESHOLD)
figure.savefig(OUT / 'copy_probability.pdf', bbox_inches='tight')
display(figure)
plt.close(figure)"""

GAINS_MD = """## Remove-one gains
Span and token precision at 0.95 with one cause's false positives taken out and every other cause left standing (the
token false positive of a word split into runs of two causes stays). The gains do not add up across causes in token
precision, and they are what the precision would be, not a recipe: some causes are gold gaps, some are the gate."""

GAINS = """gains = rep.removal_gains(frames.documents, runs, frames.tokens, main.cause, MAIN_THRESHOLD)
gains.to_csv(OUT / 'removal_gains.csv', index=False)
display(gains.pivot(index='removed', columns='benchmark', values=['span_gain', 'token_gain']).round(3))
display(gains.pivot(index='removed', columns='benchmark', values=['span_fp_removed', 'token_fp_removed']))"""

EXAMPLES_MD = """## Examples
Six runs per benchmark and cause at 0.95, a deterministic spread (smallest hashes of benchmark, line and offset):
`⟦gold⟧`, `⟨ignored annotation⟩`, `«selected»` (RADAR's selection before the ignored regions are cut), `⏎` a line break."""

EXAMPLES = """for benchmark in rep.BENCHMARK_NAMES:
    for cause in rep.CAUSES:
        part = main[main.benchmark.eq(benchmark) & main.cause.eq(cause)]
        if part.empty:
            continue
        print(f'=== {rep.name(benchmark)} / {cause} ({len(part):,} runs)')
        for _, row in rep.examples(part, 6).iterrows():
            print(f"  p={row['min_p']:.2f} [{row['run_shape']}] {row['context']}")"""

FINDINGS = """## Findings
Run of 2026-10-02 (diagnosis job 493534, notebook job 493590): copy threshold 0.95, claimed scope, own evidence;
268,468 span false-positive runs and 327,729 token false positives pooled over Nemotron, 300k and REDACT. Every one of
the 483,465 (document, threshold) pairs equals its mask-coverage cache row; pooled span / token precision is
0.715 / 0.788 at 0.95, 0.843 / 0.884 at 0.7 and 0.874 / 0.906 at 0.5, as in `benchmark_eval.ipynb`.

- **The threshold is the main lever.** From 0.5 to 0.95 the false-positive runs grow 2.9x (92k -> 268k) for 5 % more
  gold spans touched (642k -> 675k). At 0.95, 56 % of the false-positive runs have their lowest P(copy) in [0.7, 0.95),
  so they exist only because of the high threshold; 3 % of the selected gold spans do (95 % are selected below 0.5).
- **Single tokens: yes as a shape, not as fragmentation.** 85 % of the runs cover one word (55 % a whole word, 29 % part
  of one: the `50` of `$50,000`, one digit of `09:42:58`), 1.22 false-positive tokens per run against 1.63 / 1.81 / 2.93
  for Piiranha / OpenPipe / OPF. That is why span precision sits below token precision: the hits are multi-token gold
  spans, the misses one-word runs. One word split into several runs is rare (2-6 % of the runs): widening the
  selection to whole words moves span precision only from 0.715 to 0.725.
- **Distance: mostly far.** 16 % of the runs touch gold, 30 % lie within two tokens of it, and half are 11 or more tokens
  away or in a document without in-scope gold (11 %). Per clean token the gate does select more next to PII on 300k
  (11 % one token away against 3 % at 21-50; mean P(copy) dips from 0.985 to 0.94) and a little on Nemotron (1.8 %
  adjacent against 0.7 %); REDACT selects about 6 % next to gold and 4 % everywhere else.
- **Whitespace and offsets: not the cause.** None of the 11.2M stored gate triples is misaligned with its text,
  0.1-0.7 % of the runs abut a gold character the selection missed (the shift signature), no gold value carries outer
  whitespace, and whitespace is never scored. The only space-related effect is scripts without word spaces, where a
  particle or honorific glued to the value is selected with it (`1992.07.23으로`, `王芳先生`): 3 % of the runs that touch
  gold on their left, 1 % on their right.
- **Gold borders: the borders are fine; RADAR spills past them.** The part `gold_anchor` trims off an annotation holds
  0.1 % of the runs, and scoring on the raw borders moves span precision by +0.0002. But 14.5 % of the runs spill into
  the word next to gold: `in`, `of`, `state of`, `county` around Nemotron cities; field keys (`Street`, `Name`, `Email`,
  `Bundesland`, `<City>`) around 300k values; time zones, titles and greetings around REDACT speakers (`CET`, `from`,
  `先生`, `Evet`). Cities and streets spill most (CITY 10 % left / 8 % right of the selected spans, 300k STREET
  13 % / 9 %, PERSON_NAME 3.5 % / 2.2 %).
- **What they are** (share of the runs; span-precision gain if that cause alone were removed, pooled):
  numbers 33 % (+0.074; 52 % of Nemotron's runs: amounts, percentages, durations and lab values in structured
  documents; REDACT log timestamps, ids and versions; 300k enumerations); other words 25 % (+0.054: salutations and
  function words in 300k's German / Dutch letters, vehicle and product names, REDACT `worknote` headers, place names);
  gold-border spills 14.5 % (+0.031); words next to an out-of-scope annotation 7.8 % (+0.016: `the` / `at` before
  organisations, `bic`, `cvv`, `state`, `country`, `sex` keys before unclaimed values); field labels and template
  markup 7.3 % (+0.015: `[Your Name]`, `[Leave Blank]`, XML / JSON keys); words annotated as scored gold elsewhere in the
  benchmark 7.1 % (+0.015); annotated only out of scope elsewhere 4.2 % (+0.009); gender / age words 1.4 % (+0.003);
  anchoring trims 0.1 % (0).
- **Where.** The worst 10 % of the documents hold 59 % of the runs; Nemotron's structured documents (tables) hold 73 %
  of its runs (span precision 0.765 against 0.890 unstructured); REDACT's log entries reach 0.396.
- **Gold gaps.** Part of the false positives is PII the gold leaves out, REDACT above all: chat speakers (`julia.s:`,
  `Agent Дмитрий:`, `Sarah_Cohen:`), a full street address in Bratislava and one in São Paulo, an IMEI, an IBAN;
  Nemotron leaves ages (`a 75-year-old`, `age 56`) and gender words unannotated. They are counted as RADAR's errors by
  any masking-precision table.
- **Limitation.** The gate reads the profile sampled for each document, so whether a given false positive depends on
  that profile needs a GPU rerun with several profiles per document.

Not applied, for discussion: reading the gate at 0.7 (or reporting 0.5 / 0.7 / 0.95 side by side); a rule that edits a
bare number only when it looks like an identifier (up to +0.07 span precision, to be checked against the numeric PII
it would keep); and a note on the gold gaps next to the REDACT and Nemotron precision."""

CELLS = [
    ("markdown", INTRO),
    ("code", CONFIG),
    ("markdown", OVERVIEW_MD),
    ("code", OVERVIEW),
    ("markdown", SINGLE_MD),
    ("code", SINGLE),
    ("markdown", DISTANCE_MD),
    ("code", DISTANCE),
    ("markdown", WHITESPACE_MD),
    ("code", WHITESPACE),
    ("markdown", BORDERS_MD),
    ("code", BORDERS),
    ("markdown", CAUSES_MD),
    ("code", CAUSES),
    ("markdown", THRESHOLD_MD),
    ("code", THRESHOLD),
    ("markdown", GAINS_MD),
    ("code", GAINS),
    ("markdown", EXAMPLES_MD),
    ("code", EXAMPLES),
    ("markdown", FINDINGS),
]

MAGIC = """%cd ..
%load_ext autoreload
%autoreload 2
"""


def build() -> dict:
    """The diagnosis notebook as nbformat 4 JSON."""
    cells = []
    for index, (kind, source) in enumerate([("code", MAGIC), *CELLS]):
        cell = dict(cell_type=kind, id=f"precision-{index:02d}", metadata={}, source=source.splitlines(keepends=True))
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    return dict(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, nbformat=4, nbformat_minor=5)


def main() -> None:
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {TARGET}")


if __name__ == "__main__":
    main()
