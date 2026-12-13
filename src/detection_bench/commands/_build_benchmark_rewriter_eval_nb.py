"""Build the independent notebook for output-based rewriter estimates."""
import json
from pathlib import Path

CELLS = [
('markdown', '''# Rewriter output evaluation

Anonymizer, Privasis Cleaner, PII-RADAR (`radar` and `radar_lora_2x`, the checkpoint used by the masking notebook),
and OpenPipe in replacement mode (`openpipe_radar`), evaluated from saved outputs with deterministic CPU heuristics.
These are estimates of lexical editing and identifier retention, not proof of semantic anonymity or preserved meaning.

**Three separate views:** PII edits, original identifiers remaining anywhere in the output, and edits to non-PII content.
Anonymizer, PII-RADAR, and OpenPipe replacement pairs are replayed against the output; actual edits are reconstructed
inside verified operations. PII-RADAR copy-gate probabilities are not scoring evidence here: unchanged output earns no
edit credit. Privasis and missing or failed replays use minimum-edit token alignment. Alignment never reads gold annotations.
Unicode compatibility, case, whitespace and punctuation-only changes earn no credit.

Token precision/recall/F1 count changed source tokens once. Entity-change recall requires a substantive edit inside an
entity; strict entity coverage requires a change inside every lexical token of that entity. This is deliberately
different from the masking notebook's strict coverage of every character. `John Smith → Alex Smith` changes the entity,
gets partial token coverage, and retains an identifying unit. Shared letters inside a different word are not treated as
an unchanged word. Span precision/F1 are omitted because overlap-based span precision rewards broad deletion.

Retention checks reuse the repository's whole-value and identifying-unit rules. Whole retention, partial retention,
all identifying units retained despite a changed whole value, and no detected retention are reported separately.
A repeated identifier elsewhere can therefore trigger retention even when the evaluated occurrence was replaced.
Non-PII edits measure lexical preservation, not semantic utility. Insertions earn no source-removal credit.

Per-system scopes match the existing evaluator; a common-category view uses the intersection across selected systems.
SPY and Privasis annotations are incomplete: their apparent precision includes unannotated PII edits as false positives.
The complete-gold cross-benchmark table avoids this limitation. Anonymizer's contextual exemptions for public figures
and large cities are not encoded by category scope and may still disagree with benchmark annotations.
'''),
('code', '''from pathlib import Path
import os
import sys
ROOT = Path.cwd()
if not (ROOT / 'src').is_dir() and (ROOT.parent / 'src').is_dir():
    ROOT = ROOT.parent
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import pandas as pd
from IPython.display import display
from src.detection_bench.benchmarks import rewriter_eval as rw
from src.detection_bench.benchmarks.eval import benchmark_files
from src.detection_bench.benchmarks.registry import EVAL_BENCHMARK_NAMES
from src.detection_bench.benchmarks.kind_scope import claimed_scope
from src.detection_bench.benchmarks.labels import PII_KINDS
from src.detection_bench.common.paths import split_scrubbed_stem

WORKERS = int(os.environ.get('BENCHMARK_REWRITER_WORKERS', '4'))
LIMIT = int(os.environ['BENCHMARK_REWRITER_LIMIT']) if os.environ.get('BENCHMARK_REWRITER_LIMIT') else None
FORCE = os.environ.get('BENCHMARK_REWRITER_FORCE', '0') == '1'
BENCHMARKS = tuple(filter(None, os.environ.get('BENCHMARK_REWRITER_BENCHMARKS', '').split(','))) or EVAL_BENCHMARK_NAMES
PATHS = [p for p in benchmark_files(BENCHMARKS) if rw.included_system(split_scrubbed_stem(p)[1])]
SYSTEMS = sorted({split_scrubbed_stem(p)[1] for p in PATHS})
SCOPES = {s: sorted(claimed_scope(s, PII_KINDS)) for s in SYSTEMS}
display(pd.DataFrame([dict(scrubber=s, kinds=k) for s, k in SCOPES.items()]))
print('Mode:', 'FULL POPULATION' if LIMIT is None else f'SMOKE SAMPLE: first {LIMIT} records per run')
'''),
('markdown', '''## Evaluate and audit populations

Complete runs must match the original texts, annotations, languages and duplicate multiplicities. Missing/incomplete
runs are displayed. Comparison tables use the same valid document occurrences across available systems in each
benchmark; unavailable outputs and exclusions are reported explicitly. Documents without in-scope gold are excluded
from PRF, but retained in preservation diagnostics. An undefined per-document precision contributes zero to the macro
average. Micro rates always use numerator and denominator counts from the same scored population.

Versioned caches resume at file boundaries. Sample caches and exports are separate from full-population results.
'''),
('code', '''results, inventory = rw.evaluate_paths(PATHS, systems=SYSTEMS, benchmarks=BENCHMARKS,
                                       workers=WORKERS, limit=LIMIT, force=FORCE)
reports = rw.build_reports(results, systems=SYSTEMS)
reports['inventory'] = inventory
PREFIX = 'benchmark_rewriter' if LIMIT is None else f'benchmark_rewriter_sample{LIMIT}'
written = rw.write_reports(reports, prefix=PREFIX)
display(inventory.pivot(index='benchmark', columns='scrubber', values='status'))
display(reports['coverage'])
print('\\n'.join(str(p) for p in written))
'''),
('markdown', '''## Per-benchmark edit coverage and retention

Use `SCOPE = 'common'` for an identical category set across systems. Retention rates share the gold-entity denominator
and sum to one. No detected retention is a heuristic outcome, not a privacy guarantee. A whole-document deletion can
have perfect PII recall but poor token precision and a high non-PII edit rate.
'''),
('code', '''SCOPE = 'per_system'  # or 'common'
metrics = reports['metrics']
if not metrics.empty:
    main = metrics[(metrics.scope == SCOPE) & (metrics.method == 'primary')]
    display(main[['benchmark', 'scrubber', 'complete_gold', 'scored_documents', *rw.METRICS]].round(4))
    display(main[['benchmark', 'scrubber', 'documents', 'no_gold_documents', 'non_pii_edit_rate',
                  'output_source_token_ratio', 'inserted_tokens_all', 'unchanged_documents', 'empty_outputs']].round(4))
'''),
('markdown', '''## LaTeX tables

The layout matches `benchmark_eval.ipynb`: systems are rows, benchmarks are grouped columns, and the last group is
**Micro avg (complete gold)**. Values use three decimals, missing values `--`, and no bold or underlining.
Only SPY/Privasis precision and F1 are grey; recall stays in normal text. The token table shows **Precision / Recall / F1**.
The entity table uses **Strict recall / Any-edit recall**, since this evaluation does not define entity precision or F1.
Three additional tables show **Precision**, **Recall**, and **F1** separately
(`outputs/detection_bench/benchmark_rewriter_precision.tex`, `*_recall.tex`, `*_f1.tex`). Each benchmark has
**Span level / Token level** columns; scrubbers are rows. Span recall is strict entity recall; span precision
and F1 are undefined in this evaluation and shown as `--`.
Cross-benchmark tables use the same layout with micro, macro-benchmark, and macro-document column groups.

Tables are printed below and written to `outputs/detection_bench/benchmark_rewriter_token.tex`, `outputs/detection_bench/benchmark_rewriter_entity.tex`,
and `outputs/detection_bench/benchmark_rewriter_cross_*_token.tex` / `*_entity.tex`. The combined file is
`outputs/detection_bench/benchmark_rewriter_tables.tex`. Choosing `SCOPE = 'common'` above adds a `_common` suffix;
sample runs retain their sample prefix. These tables use the existing scores without reevaluating outputs.
'''),
('code', '''from src.detection_bench.benchmarks import rewriter_tables
latex_tables = rewriter_tables.write(reports, SYSTEMS, scope=SCOPE, prefix=PREFIX)
for name, table in latex_tables.items():
    if name not in ('precision', 'recall', 'f1'):
        print(table)
'''),
('markdown', '### Precision: span and token levels\n\nScrubbers are rows; each benchmark has span-level and token-level columns.'),
('code', 'print(latex_tables["precision"])'),
('markdown', '### Recall: span and token levels\n\nScrubbers are rows; each benchmark has span-level and token-level columns.'),
('code', 'print(latex_tables["recall"])'),
('markdown', '### F1: span and token levels\n\nScrubbers are rows; each benchmark has span-level and token-level columns.'),
('code', 'print(latex_tables["f1"])'),
('markdown', '''## Across benchmarks and categories

Pooled comparisons include only benchmarks with complete runs for every selected system. The exported `benchmarks`
column records that exact set. Micro sums counts; macro-benchmark gives each benchmark equal weight;
macro-document weights each scored document equally. Per-category diagnostics use each system's declared scope.
'''),
('code', '''cross = reports['cross']
if not cross.empty:
    display(cross[(cross.scope == SCOPE) & (cross.method == 'primary')].round(4))
display(reports['categories'].round(4))
'''),
('markdown', '''## Alignment validation and sensitivity

Ledger calibration compares text-only minimum-edit alignment with edits reconstructed locally within verified
Anonymizer, PII-RADAR, or OpenPipe replacement pairs, on the first 200 eligible records per system/benchmark. This is an alignment check, not a manual
privacy assessment and not a validation on freely paraphrased Privasis outputs.

`uniform` applies text-only minimum-edit alignment to every system. `alternate` uses SequenceMatcher token alignment.
Both receive identical character refinement and scoring. Their differences measure heuristic sensitivity, not
statistical confidence intervals. Reordered prose and repeated tokens can make source edit locations ambiguous.
'''),
('code', '''display(reports['calibration'].round(4))
if not metrics.empty:
    sensitivity = metrics[metrics.scope == SCOPE].pivot(index=['benchmark', 'scrubber'], columns='method',
                                                       values=['token_f1', 'entity_change_recall', 'entity_strict_recall'])
    display(sensitivity.round(4))
    display(metrics[(metrics.scope == SCOPE) & (metrics.method == 'primary')][
        ['benchmark', 'scrubber', 'alignment_disagreement_tokens']])
'''),
('markdown', '''## Deterministic audit examples

Up to three examples per diagnostic bucket per run. Source excerpts surround the first edit; output excerpts show
the beginning of the output, so these are not necessarily aligned windows. Source intervals use original offsets.
Use the sample key and source file recorded in the cache header to inspect the complete document.
'''),
('code', '''with pd.option_context('display.max_colwidth', 180):
    display(reports['audit'])
'''),
]


def build():
    cells = []
    for i, (kind, source) in enumerate(CELLS):
        cell = dict(cell_type=kind, id=f'rewriter-{i:02d}', metadata={}, source=source.splitlines(keepends=True))
        if kind == 'code':
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    return dict(cells=cells, metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                                      'language_info': {'name': 'python'}}, nbformat=4, nbformat_minor=5)


if __name__ == '__main__':
    target = Path(__file__).resolve().parents[3] / 'notebooks/archive/benchmark_rewriter_eval_pre_unification_2026-09-24.ipynb'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(build(), indent=1, ensure_ascii=False) + '\n')
    print(target)
