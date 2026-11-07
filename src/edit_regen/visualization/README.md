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

`--watch` keeps the data warm and rerenders the selection whenever its recipe
or one of its input files changes (checked every 0.2 s); an invalid YAML save
keeps the last preview. `--config`, `--recipe`, `--data-root` and `--output`
override one family's catalog, recipe, data directory and destination, and a
recipe given on the command line is rendered whole. Restart after editing
Python code. `--formats` and `--dpi` override the recipe.

## Families

| Family | Reads | Recipe | Writes |
| --- | --- | --- | --- |
| `mia` | RMIA CSVs under `plot_data/mia` | `mia_paper.yaml` | `plots_out/paper/mia` |
| `informia` | InforMIA CSVs under `plot_data/informia`, same layout | `informia_paper.yaml` | `plots_out/paper/informia` |
| `benchmark_informia` | the InforMIA catalog's `benchmark_short` run | `benchmark_informia_paper.yaml` | `plots_out/paper/benchmark_informia` |
| `olmo7b_informia` | the InforMIA catalog's `olmo7b_nemotron` run (OLMo2 7B target) | `olmo7b_informia_paper.yaml` | `plots_out/paper/olmo7b_informia` |
| `gemma_informia` | the InforMIA catalog's `gemma_nemotron` run (Gemma3 1B target) | `gemma_informia_paper.yaml` | `plots_out/paper/gemma_informia` |
| `olmo_privasis_informia` | the InforMIA catalog's `olmo_privasis` run (OLMo on the privasis corpus) | `olmo_privasis_informia_paper.yaml` | `plots_out/paper/olmo_privasis_informia` |
| `story_source_informia` | the InforMIA catalog's `nemotron_short_by_source`: `nemotron_short` split by the LLM that wrote each story template | `story_source_informia_paper.yaml` | `plots_out/paper/story_source_informia` |
| `extraction` | pii_masker's parquet dump under `plot_data/extraction` | `extraction_paper.yaml` | `plots_out/paper/extraction` |
| `combined` | the panels' own families | `combined_paper.yaml` | `plots_out/paper/combined` |

A family (`paper.FAMILIES`) is a module with a data class and one `plot`, a
catalog in `config/visualization` (`data_root` and `detection_rates`) and a
recipe. The recipe is the registry: every entry under `visuals` is a visual,
named `<family>_...`, and `plot` draws it from the entry's options under the
`shared` defaults; `formats` and `style` are recognized everywhere. Adding a
figure is adding an entry. The `plot_data` directories are symlinks into the
producing repositories, so new files appear without a collection step.

| Visual | What it shows |
| --- | --- |
| `mia_joint_detection_relation`, `informia_joint_...` | the nemotron run's four scrubbers and four rewriters in one panel, one series per PII type |
| `mia_joint_random_detection_relation`, `informia_joint_random_...` | the same, with each treatment's random twin behind it in open grey at the same detection rate |
| `informia_masked_rewrite_detection_relation` | every rewriter (blue) against its masked twin (orange), the PII types by marker shape |
| `informia_masked_rewrite_gain_bars`, `extraction_masked_rewrite_gain_bars` | the same pairs as bars, Mask beside Rewrite per scrubber, each gain averaged over every PII type |
| `extraction_joint_gain_relation` | the extraction twin of the joint visual; with its random twins behind it too |
| `extraction_masked_rewrite_gain_relation` | the extraction twin of the masked-vs-rewrite visual |
| `benchmark_informia_{olmo,gemma}_joint_detection_relation`, `benchmark_informia_{olmo,gemma}_scrubbed_fn_attack`, each also at TPR@1%FPR (`_tpr1fpr`) | the joint visual and the scrubbed attack half on the PII benchmark documents (`benchmark_short`), one per target model; no ReGen row, since under 20 attacked documents per PII type survive it |
| `gemma_informia_joint_detection_relation`, `olmo7b_informia_joint_detection_relation`, `combined_informia_joint_target_models` | the joint visual on Gemma3 1B and on OLMo2 7B; the combined row puts OLMo2 1B, Gemma3 1B and OLMo2 7B side by side, titled, on one y scale |
| `story_source_informia_{gpt,claude,qwen}_joint_detection_relation`, `combined_informia_joint_story_sources` | the OLMo2 1B joint visual on the stories GPT, Claude or Qwen wrote, each source its own corpus (`nemotron_gpt`, ...) with its own detection rates; the combined row puts the three side by side as the target-model row does |
| `combined_informia_extraction_joint` | InforMIA joint-with-random beside extraction joint-with-random, one legend above both |
| `informia_regen_detection_relation`, `extraction_regen_gain_relation` | ReGen (`regen_lora_2x`) coloured by PII type, the eight default treatments behind it in open grey |
| `informia_regen_ip_gurom_detection_relation`, `extraction_regen_ip_gurom_gain_relation`, `combined_informia_extraction_regen_ip_gurom` | the same panels for the `regen_ip_gurom` revision, at the rates inferred in `mia_detection.yaml` |
| `informia_regen_new_better_detection_relation`, `extraction_regen_new_better_gain_relation`, `combined_informia_extraction_regen_new_better` | the same panels for the `regen_new_better` revision, at the rates inferred in `mia_detection.yaml` |
| `combined_informia_extraction_regen` | the two ReGen panels side by side |
| `informia_unscrubbed_fn_attack`, `informia_scrubbed_fn_attack`, `combined_informia_fn_attacks` | `kind: attack`: each scrubber's leftover PII attacked in the unscrubbed models and in its own scrubbed models, against its detection rate (a log-FNR axis labelled as detection), colour per PII type and shape per scrubber; the combined row shares one y scale (`sharey`) |
| `extraction_unscrubbed_fn_attack`, `extraction_scrubbed_fn_attack`, `combined_extraction_fn_attacks` | the same under extraction: the verbatim rate of each scrubber's surviving values in the unscrubbed model and in its own |
| `informia_teaser_exposure` (the teaser), `extraction_teaser_exposure` | `kind: exposure`: one point per method, its detection rate against the share of all PII the attack reaches, `regen_new_better` a red star, the other methods in a legend beside the panel |
| `combined_informia_extraction_masked_rewrite` | the two masked-vs-rewrite panels side by side |
| `gemma_informia_ours_gain`, `olmo7b_informia_ours_gain`, `combined_gemma_olmo7b_informia_ours_gain` | `kind: method_gain`: one point per method, its detection rate against its MIA leakage gain over every PII type, `regen_new_better` a red star with an arrow from its masked twin, on Gemma3 1B and OLMo2 7B; the combined row titles its panels and keeps one legend beside them (`legend: right`) |
| `olmo7b_informia_olmo1b_gain_agreement`, `gemma_informia_olmo1b_gain_agreement`, `gemma_informia_olmo7b_gain_agreement`, `combined_informia_gain_agreement` | `kind: agreement`: every scrubber's leakage gain per PII type on one target model (`csv`, x) against another (`reference_csv`, y), around y = x, with Pearson's and Spearman's correlation and the number of cells measured in both: OLMo2 1B against 7B, and each against Gemma3 1B; the combined row draws all three pairs |
| `combined_masked_rewrite_gain_bars` | the two bar panels side by side: MIA leakage gain, extractability gain; also written as a booktabs table (`.tex`), labelled `tab:<tex_label>` |

## Module map

| File | Role |
| --- | --- |
| `paper.py` | `Family`/`FAMILIES`, catalogs, the `LiveFiles` cache, `PaperStyle`, `PaperPlot`, recipes, `render_one` |
| `relation.py` | the figures both families draw: strategy names, the detection-rate file, `draw`, `bars`, legends |
| `mia.py` | `MIAData` (comparison CSV + transfer CSV), `points`, `plot` |
| `extraction.py` | `ExtractionData` (parquet runs), `points`, `plot` |
| `combined.py` | `CombinedData`, `plot`: a row of other families' panels under one legend |
| `style.py` | palette, markers, PII labels, typography |
| `__main__.py` | the CLI and the watch loop |

`points(data, **options)` is the exact frame a visual draws (one row per layer,
strategy and PII type, with the counts behind each gain); `plot(...)` returns a
`PaperPlot` holding the figure, that frame and the legend entries, and writes
nothing until `.save`. `plot(..., ax=...)` draws into a given panel, which is
how `combined` builds a row.

## The figure

Every visual relates the **PII detection rate** (x) to a **gain** over the
unscrubbed models (y). Rates are the recorded TPRs of `mia_detection.yaml`,
keyed by corpus, PII type and scrubber, because one scrubber removes a
different share of each corpus; the corpus is the prefix of the producer's
model name (MIA) or the dump's `dataset` (extraction). Every rate is floored at
a 1% FNR, since the corpus keeps at least 1% of every PII type. A masked twin
(`*_masked`) reads its rewriter's rate, and `privasis_cleaner` is folded onto
`privasis`, the name its rate carries. The x axis spans the drawn rates with a
margin rather than starting at zero.

Gain 1.0 is the unscrubbed level, drawn dashed and named "No scrubbing"; the
unscrubbed `scenario0` arm is every gain's denominator and is not drawn, since
its point is 0% detection and gain 1.0 by construction. A visual has a
treatment layer and, with `reference_csv` / `reference_runs`, a reference layer
read against it. `exclude` (MIA only) maps a strategy to the PII types whose
points are left out, for a cell that measures something other than a miss.
`style.color_by: series` (default) colours the PII types and
draws the reference behind in open grey, one legend entry under
`style.labels.reference`; `color_by: layer` colours the two layers
(`style.colors`/`labels` keyed `treatment` and `reference`) and tells the PII
types apart by marker shape. The legend sits inside the panel's empty
high-gain, low-detection corner (`legend: inside`) or above the figure
(`legend: true`), where the widest layout up to `legend_columns` that fits the
figure is used.

**MIA leakage gain** is the attack on a treatment's own models over the attack
on the same leftover PII in the unscrubbed models, from the `*_scenario0_fn_raw.csv`
transfer CSV the producer writes beside each comparison CSV (found by the run's
own baseline name, never declared). Both runs bootstrap the same rows, so the
attacks divide draw for draw; within a draw every reference's score is
averaged on both halves first, because an N-reference attack is one attack,
and the gain is the mean of the per-draw ratios. Bars are `error_scale` SDs
over draws, not confidence intervals. The treatment is named by the CSV's
`dataset`, and the recipe's `metric` (`TPR@5%FPR`, `TPR@1%FPR` or `AUC`)
selects the operating point; the axis label names none of it. `kind: bars`
draws one bar per strategy and layer instead, from `totals`: within a draw both
halves average over the PII types first and divide afterwards.

**Extractability gain** is the share of a treatment's surviving values its model
hands back verbatim over the share the unscrubbed model hands back of the same
values, matched value by value. Runs are one parquet file per model at one
`epoch`; a cell needs `min_targets` prompted targets and at least one unscrubbed
hit to be drawn. Counts come from single runs, so there are no error bars. With
`kind: bars`, `totals` averages the per-type extraction rates of the treatment
and of the unscrubbed model on the same values before dividing, and pairs
`runs` with `reference_runs` by position.

**Exposure** (`kind: exposure`) is the share of *all* PII the attack reaches
in the released model: per PII type the FNR times the scrubbed half of the
attack panel (the scrubbed models' MIA on their own leftover PII, or the share
of survivors extracted verbatim), averaged over the types, as the detection rate
on x is. It rewards detection by construction, which is the point: it is what
reaches an attacker. One point per method, the `highlight` a red star, the
others filled circles (masking: the four maskers and every `*_masked` twin) or
diamonds (rewriting), in `EXPOSURE_COLORS` (one per tool; `style.colors`
overrides). `names: all` names every method beside its point, `names:
highlight` only the star, a list the star and those methods; the rest are named
in the legend under Masking and Rewriting (`legend: right` puts it in a column
beside the panel). `places` sets a name's offset,
`[dx, dy, align]` in points with a fourth item `leader` for a line to the
point. x starts at `detection_from` (70); y is linear to 1% and log above, so
the methods near zero read as near zero and the rest keep apart. The unscrubbed
level is the dashed "No scrubbing" line, past a break in the axis.
`frontier_without` lists the methods (besides the highlight) left out of the
prior-work frontier, the staircase no other method passes on both axes, drawn
dashed with the region it dominates shaded up to the unscrubbed level. `arrow_from`
names a method to draw an arrow from to the star, labelled "N× lower leakage" by
the ratio of their exposures, `arrow_label_at` of the way up from the star (0.5).
`kind: method_gain` is the same panel with each method's MIA leakage gain over
every PII type on y (`totals`), on a linear axis from below the unscrubbed 1.0.

`PaperStyle` knobs: `width_pt` (230 one column, 480 two), `height_in`,
`font_size` (labels and legend one point smaller, ticks two), `label_size`
(the axis labels alone), `legend_size` (the legend alone), `marker_size`, `linewidth`, `dpi`, `legend`,
`legend_columns`, `yscale`, `color_by`, `colors`, `labels` (over the defaults,
which name every `regen_*` revision "PII-RADAR", a `_masked` one "PII-RADAR (detection+masking)"). Native widths are
kept on export and PDF fonts are embedded; use `\columnwidth` for one-column
and `\textwidth` for two-column figures.
