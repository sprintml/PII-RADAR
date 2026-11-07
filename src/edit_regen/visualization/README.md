# Visualization: paper figures

CPU-only figures from evaluation outputs. Nothing here loads a checkpoint,
tokenizer, training cache, GPU or W&B session. A visual is a PNG and a PDF, and a
figure of bars can also write its values as a LaTeX table (`formats: [tex]`).

```bash
uv sync --frozen --extra plots
python -m src.edit_regen.visualization --list-visuals
python -m src.edit_regen.visualization                                   # every visual of every family
python -m src.edit_regen.visualization --family informia --watch         # one family, rerendered on save
python -m src.edit_regen.visualization --visual combined_informia_extraction_joint --formats pdf
python -m pytest -q tests/test_visualization.py
```

`--visual` and `--family` take several names. `--watch` keeps the data warm and
rerenders the selection whenever its recipe or one of its input files changes
(checked every 0.2 s); an invalid YAML save keeps the last preview. `--recipe`
renders a recipe file outside `config/visualization`, `--data-root` reads one
family's data from another directory, `--output` writes everything to one
directory, and `--formats` and `--dpi` override the recipes. Restart after
editing Python code.

## Families and recipes

A family is a recipe file, `config/visualization/<family>_paper.yaml`, written
to `plots_out/paper/<family>`. There is no registry besides those files:
adding a figure is adding an entry, adding a family is adding a file.

```yaml
version: 1
reader: mia                   # mia (RMIA and InforMIA CSVs), extraction (parquet dumps) or combined
data_root: plot_data/informia # paths in the visuals are relative to it; a live symlink into the producer
shared:                       # every visual's defaults; one only another kind takes is ignored
  metric: TPR@5%FPR
  style: {width_pt: 220, legend: inside}
visuals:
  informia_joint_detection_relation:   # named <family>_...
    csv: nemotron_short/reference_pii_losses/privasis_informia_4refs_raw.csv
    strategies: [openpipe, piiranha, presidio]
```

| Families | Reader | Data |
| --- | --- | --- |
| `mia` | `mia` | RMIA CSVs under `plot_data/mia` |
| `informia`, `benchmark_informia`, `gemma_informia`, `olmo7b_informia`, `olmo_privasis_informia`, `story_source_informia` | `mia` | InforMIA CSVs under `plot_data/informia`, one run (target model, corpus or split) per family |
| `extraction`, `story_source_extraction` | `extraction` | pii_masker's parquet dump under `plot_data/extraction`; `story_source_extraction` reads its `nemotron_by_source` split, one corpus per LLM that wrote the story template |
| `combined` | `combined` | a row of other families' visuals, each from its own recipe entry |

Every visual's options are its entry over `shared`. `kind` picks what is drawn
(`relation` by default); every other option goes to whichever of the kind's
data and drawing functions names it, and an option no kind takes is an error.
`formats`, `style` and (for bars) `tex_label` are recognized everywhere.
`--list-visuals` lists every visual; the comment above each recipe entry says
what it shows.

| `kind` | Readers | Draws |
| --- | --- | --- |
| `relation` | mia, extraction | detection rate against the gain, one series per PII type; `reference_csv`/`reference_runs` add a reference layer read against it |
| `bars` | mia, extraction | the gain over every PII type, one bar per strategy and layer, pairs by position; also a table |
| `attack` | mia, extraction | one `half` of the gain itself (`unscrubbed` or `scrubbed`) on a log-FNR axis labelled as detection |
| `exposure` | mia, extraction | one point per method: the share of all PII the attack reaches, `highlight` a red star |
| `method_gain` | mia | one point per method: its gain over every PII type |
| `agreement` | mia | `csv`'s gain against `reference_csv`'s, one point per scrubber and PII type, around y = x |
| (row) | combined | `panels` side by side under one legend; `titles`, `sharey` |

## Module map

| File | Role |
| --- | --- |
| `data.py` | `DataError`, the strategy/corpus/layer vocabulary, detection rates, `LiveFiles` (every reader's base) |
| `style.py` | palette, markers, names (`label`), `PaperStyle` with its `rc()` and `figure()` |
| `panels.py` | the drawers `relation`, `agreement`, `attack`, `bars` (+ `tex_table`), and the legends |
| `exposure.py` | the per-method panel (`exposure`, `method_gain`): its data and its broken axis |
| `paper.py` | `Family` (a recipe), `families`, `visual_index`, `Kind` and `plot_kind`, `PaperPlot` |
| `mia.py`, `extraction.py` | a `Reader`, its data functions, `KINDS` and `plot` |
| `combined.py` | a `Reader` over the panels' families and `plot` |
| `__main__.py` | the CLI and the watch loop |

A data function (`mia.points`, `extraction.totals`, ...) returns the exact
frame a visual draws, with the counts behind each value. `plot(data, **options)`
returns a `PaperPlot` holding the figure, that frame and the legend entries,
and writes nothing until `.save`; `plot(..., ax=...)` draws into a given panel,
which is how `combined` builds a row. Readers that share a data directory share
one warm cache.

## The figure

Every relation relates the **PII detection rate** (x) to a **gain** over the
unscrubbed models (y). Rates are the recorded TPRs of `mia_detection.yaml`,
keyed by corpus, PII type and scrubber; the corpus is the prefix of the
producer's model name (MIA) or the dump's `dataset` (extraction). Every rate is
floored at a 1% FNR. A masked twin (`*_masked`) reads its rewriter's rate, and
`privasis_cleaner` is folded onto `privasis`. The x axis spans the drawn rates
with a margin rather than starting at zero.

Gain 1.0 is the unscrubbed level, drawn dashed and named "No scrubbing"; the
unscrubbed `scenario0` arm is every gain's denominator and is not drawn.
`exclude` (MIA) maps a strategy to the PII types whose points are left out, for
a cell that measures something other than a miss. `style.color_by: series`
(default) colours the PII types and draws the reference behind in open grey,
one legend entry under `style.labels.reference`; `color_by: layer` colours the
two layers (`style.colors`/`labels` keyed `treatment` and `reference`) and
tells the PII types apart by marker shape.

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

Bars (`kind: bars`) average both halves over the PII types before dividing.

**Exposure** is per PII type the FNR times the scrubbed half of the attack
panel, averaged over the types. The `highlight` is a red star, the others
filled circles (masking) or diamonds (rewriting) in `exposure.METHOD_COLORS`.
`names: all | highlight | [methods]` names methods beside their points, the
rest in the legend under Masking and Rewriting; `places` sets a name's offset
`[dx, dy, align(, leader)]`. x starts at `detection_from` (70); y is linear to
1% and log above, with the unscrubbed level past a break in the axis.
`frontier_without` draws the prior-work Pareto frontier without the listed
methods; `arrow_from` an arrow from that method to the star, labelled by their
ratio, `arrow_label_at` of the way up.

`PaperStyle`: `width_pt` (230 one column, 480 two), `height_in`, `font_size`
(labels and legend one point smaller, ticks two), `label_size`, `legend_size`,
`marker_size`, `linewidth`, `dpi`, `legend` (`true` above, `inside`, `right`,
`false`), `legend_columns`, `yscale`, `color_by`, `colors`, `labels` (over the
defaults, which name every `regen_*` revision "PII-RADAR"). Native widths are
kept on export and PDF fonts are embedded; use `\columnwidth` for one-column
and `\textwidth` for two-column figures.
