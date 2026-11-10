# Visualization: the paper's figures

CPU-only figures from evaluation outputs. Nothing here loads a checkpoint,
tokenizer, training cache, GPU or W&B session. Every figure the paper includes
is rendered, under the file name the paper includes it by, as a PNG and a PDF.

```bash
uv sync --frozen --extra plots
python -m src.edit_regen.visualization                                  # every figure -> plots_out/paper/<name>.{png,pdf}
python -m src.edit_regen.visualization --visual missed_tpr --watch      # one figure, rerendered on save
python -m src.edit_regen.visualization --visual informia_ours_gain      # one panel on its own -> plots_out/paper/panels/
python -m src.edit_regen.visualization --list-visuals                   # the figures, then every panel
python -m pytest -q tests/test_visualization.py
```

`--visual` takes several names, figures or panels. `--watch` keeps the data warm
and rerenders the selection whenever a recipe or one of its input files changes
(checked every 0.2 s); an invalid YAML save keeps the last preview. `--output`
writes everything to one directory, `--dpi` sets the PNGs' resolution, and
`--config` reads the recipes from another directory. Restart after editing
Python code.

## Figures and panels

`config/visualization/figures.yaml` lists the paper's figures, then the few kept
outside it (OLMo2 1B on the privasis corpus). A figure is one
panel drawn as it stands (`panel`), or a row of panels under one legend
(`panels`), each drawn from its own entry with its own y scale; `titles` names
the panels, `sharey` puts them on one y scale, and `style` sizes the row, with
the legend above it or, with `legend: right`, beside it.

The panels are entries of `config/visualization/panels/<family>.yaml`, one file
per data source and target model:

```yaml
version: 1
reader: mia                   # the module that reads and draws it: mia, extraction or benchmark
data_root: plot_data/informia # paths below are relative to it; a live symlink into the producer
shared:                       # every panel's defaults; one only another kind takes is ignored
  metric: TPR@5%FPR
  style: {width_pt: 220, legend: inside}
visuals:
  informia_joint_detection_relation:
    csv: nemotron_short/reference_pii_losses/privasis_informia_4refs_raw.csv
    strategies: [openpipe, piiranha, presidio]
```

| Panels | Reader | Data |
| --- | --- | --- |
| `informia`, `gemma_informia`, `olmo7b_informia`, `story_source_informia` | `mia` | InforMIA CSVs under `plot_data/informia`: OLMo2 1B, Gemma3 1B, OLMo2 7B, and OLMo2 1B split by the LLM that wrote the story template |
| `olmo_privasis_informia`, `privasis_rmia` | `mia` | OLMo2 1B on the privasis corpus: InforMIA under `plot_data/informia/olmo_privasis`, and the earlier RMIA runs (scrubbed, random replacement, rewritten) under `plot_data/mia` |
| `extraction`, `story_source_extraction` | `extraction` | pii_masker's parquet dump under `plot_data/extraction`, whole and split by story source |
| `benchmark` | `benchmark` | the frames pii_masker's benchmark notebooks export, `plot_data/benchmark` -> `/storage4/bartekmarek/projects/pii_masker/out` |

Every panel's options are its entry over `shared`. `kind` picks what is drawn
(`relation` by default); every other option goes to whichever of the kind's
data and drawing functions names it, and an option no kind takes is an error.
`style` and `ylabel` are recognized everywhere.

| `kind` | Readers | Draws |
| --- | --- | --- |
| `relation` | mia, extraction | detection rate against the gain, one series per PII type; `reference_csv`/`reference_runs` add a reference layer behind it in open grey; mia's `exclude` leaves named strategy/PII cells out, and its `csv` may list one corpus's runs, each strategy divided by its own run's baseline |
| `attack` | mia, extraction | one `half` of the gain itself (`unscrubbed` or `scrubbed`) on a log-FNR axis labelled as detection |
| `agreement` | mia | `csv`'s gain against `reference_csv`'s, one point per scrubber and PII type, around y = x |
| `method_gain` | mia, extraction | one point per method: its gain over every PII type, `highlight` a red star, `arrow_from` an arrow to it |
| `method_score` | mia | one point per method: its scrubbed models' attack on the PII it missed, against the unscrubbed level |
| `cost_frontier` | benchmark | throughput against a detection score, the prior methods' Pareto frontier shaded |
| `replacement_shape` | benchmark | per rewriter, its replacements' outcomes beside the share its ten commonest values take (a figure of its own) |

## Module map

| File | Role |
| --- | --- |
| `data.py` | `DataError`, the strategy/corpus/layer vocabulary, detection rates, `LiveFiles` (every reader's base) |
| `style.py` | palette, markers, names (`label`), `PaperStyle` with its `rc()` and `figure()` |
| `panels.py` | the drawers `relation`, `agreement`, `attack`, and the legends |
| `methods.py` | the per-method panel (`method_gain`, `method_score`) and the method legend the cost frontier shares |
| `paper.py` | `Family` (a recipe), `families`, `visual_index`, `Kind` and `plot_kind`, `PaperPlot` |
| `mia.py`, `extraction.py`, `benchmark.py` | a `Reader`, its data functions, `KINDS` and `plot` |
| `combined.py` | the figures: a panel as it stands, or a row of panels |
| `__main__.py` | the CLI and the watch loop |

A data function (`mia.points`, `extraction.totals`, ...) returns the exact
frame a panel draws, with the counts behind each value. `plot(data, **options)`
returns a `PaperPlot` holding the figure, that frame and the legend entries,
and writes nothing until `.save`; `plot(..., ax=...)` draws into a given panel,
which is how a row is built. Readers that share a data directory share one warm
cache.

## The quantities

Every relation relates the **PII detection rate** (x) to a **gain** over the
unscrubbed models (y). Rates are the recorded TPRs of `mia_detection.yaml`,
keyed by corpus, PII type and scrubber; the corpus is the prefix of the
producer's model name (MIA) or the dump's `dataset` (extraction). Every rate is
floored at a 1% FNR. A masked twin (`*_masked`) reads its rewriter's rate, and
`privasis_cleaner` is folded onto `privasis`. Gain 1.0 is the unscrubbed level,
drawn dashed and named "No scrubbing"; the unscrubbed `scenario0` arm is every
gain's denominator and is not drawn.

**MIA leakage gain** is the attack on a treatment's own models over the attack
on the same leftover PII in the unscrubbed models, from the
`*_scenario0_fn_raw.csv` transfer CSV beside each comparison CSV (found by the
run's own baseline name). Within a draw every reference's score is averaged on
both halves first, and the gain is the mean of the per-draw ratios; bars are
`error_scale` SDs over draws (1.96 unless set), not confidence intervals.
`metric` (`TPR@5%FPR`, `TPR@1%FPR` or `AUC`) selects the operating point.

**Extractability gain** is the share of a treatment's surviving values its
model hands back verbatim over the share the unscrubbed model hands back of the
same values, matched value by value, at one `epoch`; a cell needs `min_targets`
prompted targets and one unscrubbed hit. Single runs, so no error bars.

A **method's gain** (`method_gain`) averages both halves over the PII types
before dividing; its detection rate is the mean over the same types. x starts at
70%; the other methods are filled circles (masking) or diamonds (rewriting) in
`methods.METHOD_COLORS`, named in the legend under Masking and Rewriting unless
`names` lists them (`all`, `highlight` or a list); `places` sets a name's offset
`[dx, dy, align(, leader)]`.

`PaperStyle`: `width_pt` (230 one column, 480 two), `height_in`, `font_size`
(labels and legend one point smaller, ticks two), `label_size`, `legend_size`,
`marker_size`, `linewidth`, `dpi`, `legend` (`true` above, `inside`, `right`,
`false`), `legend_columns`, `yscale`, `colors`, `labels` (over the defaults,
which name every `regen_*` revision "PII-RADAR"). Native widths are kept on
export and PDF fonts are embedded; use `\columnwidth` for one-column and
`\textwidth` for two-column figures.
