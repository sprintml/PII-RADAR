# Visualization: fast paper iterations

CPU-only figures and LaTeX tables from evaluation outputs. Nothing here loads a
checkpoint, tokenizer, training cache, GPU or W&B session.

| Workflow | Command | Reads | Writes |
| --- | --- | --- | --- |
| MIA paper visual | `paper --visual mia_NAME`, or `paper` for all | live symlinks under `plot_data/mia` | one plot/table under `plots_out/paper/mia` |
| Extraction paper visual | `paper --visual extraction_gain_relation` | live symlinks under `plot_data/extraction` | one plot/table under `plots_out/paper/extraction` |

```bash
uv sync --frozen --extra plots
python -m src.edit_regen.visualization paper --list-visuals
python -m src.edit_regen.visualization paper --visual mia_scrubber_detection_relation --kind both --formats png pdf svg
python -m src.edit_regen.visualization paper --visual mia_rewrite_detection_relation --watch
python -m src.edit_regen.visualization paper --visual extraction_gain_relation --formats png pdf
python -m src.edit_regen.visualization paper            # every visual of every family
python -m src.edit_regen.visualization paper --family mia --watch   # one family, whole
python -m pytest -q tests/test_mia_visualization.py
```

## Module map

| File | Role |
| --- | --- |
| `data.py` | repository root, `DataError`, hashed JSON helpers |
| `style.py` | palette, typography, markers and shared axes helpers ported from `sources/plot_utils.py` (keep in sync) |
| `paper.py` | single-visual framework: `PaperStyle`, `PaperTable`, `PaperPlot`, `LiveFiles` cache, `dot_rows`/`series_legend`, recipes, `render_one`, watch loop |
| `mia_data.py`, `mia.py` | `MIAData` readers for the RMIA CSVs, and the MIA visuals |
| `extraction.py` | `ExtractionData` reader for pii_masker's extraction records, and the extraction visual |

Add a paper visual as one `plot_NAME`/`table_NAME` pair in its family module,
register it in that module's `PLOTS`/`TABLES`, and give it a recipe entry.

## Paper visuals

Each visual is a plot/table pair sharing one data builder. Functions return
objects without writing; call `.save(...)` for the outputs you want. `.data` is
the exact displayed selection and `plot.table` the matching table. A plot writes
`NAME.png`, `NAME.csv`, `NAME.caption.txt` and `NAME.plot.json` (settings and
input/output hashes); table mode writes `NAME.tex`, a fast `NAME.table.png`
layout sketch (not a LaTeX rendering), the same CSV/caption and `NAME.table.json`.
Only requested formats are updated, so re-export PDF/SVG once parameters settle.

Recipes live in `config/visualization/mia_paper.yaml` (`shared` defaults, then
one entry per visual; `kind`, `formats`, `digits` and `style` are recognized
everywhere). CLI `--kind`, `--formats`, `--dpi`, `--recipe`, `--config`,
`--data-root` and `--output` override them; `--output` is the exact destination
directory. `--visual NAME` renders one; without it every registered visual of
every family is rendered, grouped by family so each family's inputs are parsed
once for all of them. `--family mia` narrows that to one family, which is also
how one family's own `--config`/`--recipe` is rendered whole: naming those files
for a selection spanning several families is refused, since they belong to one. `--watch` keeps data and imports warm, rerenders on recipe or input
changes every 0.2 s, and keeps the last preview after invalid YAML — one save
rerenders whichever visuals were selected. Restart after editing Python code or
the catalog.

`PaperStyle` controls native `width_pt` (230 one column, 480 two), `height_in`
(`null` for row-aware automatic height), `font_size`, `label_size`,
`marker_size`, `linewidth`, preview `dpi`, `title`, `panel_titles`, `legend`
(`true` above the figure, `"inside"` in the panel, `false` for none),
`legend_columns`, `yscale` (`linear` or `log`), `annotate`, `xlim`, `ylim`,
`sharex`, `sharey`, `colors` and `labels`. `font_size` moves the whole
hierarchy — titles and legend one point below it, ticks two — and `label_size`
then sets the axis labels alone, both of them, since Matplotlib keeps no
separate x/y label size. `title` is the figure's suptitle; `panel_titles: false`
drops the per-panel titles instead, for a figure whose caption already names
what each panel holds. Native widths are preserved on export; SVG text stays
editable and PDF fonts are embedded. Anything else is ordinary Matplotlib on the
returned figure and axes.

### MIA visuals

Ports of `multimodal_memorization/notebooks/new_mias.ipynb`, reading the RMIA
comparison CSVs of `eval_reference_pii_rmia_privasis.py` directly. The
reference-ratio attack in those CSVs is the only attack this family reports: no
prepared loss pickle is read and no per-reference loss attack is run. `mia.yaml`
sets the roots and the detection-rate file; `mia_paper.yaml` holds the recipes.
Inputs are selected by recipe (`csvs`), and new files under the live symlinks
appear immediately, with no collection step. Every visual relates the measured
PII detection rate (TPR, %) to **leakage gain**. The rate is plotted as
measured, on a linear axis ascending to the right, so most scrubbers sit in the
80–99% band; the 1% FNR floor keeps a perfect rate off the frame. The axis spans
the selected rates with a margin rather than starting at zero, because the
unscrubbed point is withheld and the stretch below the weakest scrubber would
otherwise be empty; every panel of a figure shares that one span, and
`style.xlim` overrides it.

Gain is a ratio, so the recipes draw it on a log y-axis (`style.yscale`), whose
labelled ticks are the 1-1.5-2-3-5-7 levels it spans: the treatments crowd
between 1 and 2.5 while a single email point reaches 6.6, and a linear axis
spends most of its height on the gap. The legend sits inside the panel
(`legend: inside`) in one column, because the relation leaves the high-gain,
low-detection corner empty and an outside legend would spend a fifth of the
figure's height on itself; the heading is then the legend's title rather than a
first entry. `style.legend_columns` asks for a legend width either way. Above
the figure, without one every series goes on a single line, and the request is
only a starting point, because an overflowing figure legend is drawn past the
frame rather than clipped, so the widest layout that measurably fits is used
(three columns holds down to about 260 pt). Inside the panel the legend clips to
its axes, so it is drawn as asked.

Leakage gain is the attack on a treatment's own models divided by the attack on
the same leftover PII in the unscrubbed (`scenario0`) models, so 1.0 means a
treatment's residue is no more exposed than it would be with no scrubbing at
all. The unscrubbed `scenario0` arm is the denominator of every gain but is not
drawn: its point is 0% detection and gain 1.0 by construction, which is exactly
the dashed reference line every panel carries and names in the legend, so the
recipes leave it out of `strategies` and the caption says so. Gain is reported at the one attack metric
the recipe selects — `TPR@5%FPR`
(the default), `TPR@1%FPR` or `AUC` give different gains — and the metric is
named in the prose rather than on the axis, so the y-label is plain
`Leakage Gain`. No visual sweeps several metrics. Raw attack scores are never
plotted; both halves of the ratio stay in the exported table as
`mia_pct`/`baseline_pct`.

The denominator is not declared per treatment. It is the `*_scenario0_fn_raw.csv`
sibling that `eval_reference_pii_rmia_privasis.py` writes beside each
`*_raw.csv`, whose models are always the baseline and whose datasets name the
treatment whose false negatives were attacked; both runs bootstrap the same rows
from the same seed, so the attacks divide draw for draw. Deriving the pair rather
than declaring it makes it impossible to divide a treatment by another run's
baseline by accident.

A run that trained no unscrubbed arm is the one exception, and it says so:
`unscrubbed_from` names the run that lends it one. Random replacement has no
`scenario0` of its own — replacing every PII is not the absence of scrubbing — so
both its `scenario0` point and the denominator of every gain come from the
scrubber run. That run resampled its own false negatives, so a borrowed
denominator is a ratio of attacks on same-sized leftover sets of the same
scrubber, not a draw-for-draw pairing; the caption says so on every visual that
uses one. A run that has its own `scenario0` is refused a borrow.

`reference` names a cohort to read a figure against rather than to draw: it is
summarised exactly like `csvs` but plotted behind every panel as open grey
markers, same marker shape, no error bars. It claims no panel and no row of its
own — only the `csvs` cohorts do — and it joins the legend under its own label,
which replaces the PII-type heading, since the entries are then no longer all
PII types. Its rows stay in the exported table under `layer: reference`. The
random visual uses it to put the scrubber run behind: both arms mask the same
share of each PII type, and the recorded rate is the scrubber's either way, so a
pair shares one vertical. The grey marker is the scrubber's own choice of which
PII to mask and the coloured one is the same share masked at random, so the
distance between them is what that choice bought.
A reference label that collides with a drawn cohort's is refused.

Three visuals share one implementation, differing only in the cohort their
`csvs` names and the `strategies` they select. The **scrubbers** that detect and
mask PII are OpenPipe, PIIRanha, Presidio and the privacy filter; the
**rewriters** are OpenPipe + ReGen, Anonymizer 4B and PrivASIS, which rewrites
the document instead of masking the spans it detects and so is drawn there
alone. ReGen-Text is attacked and loaded but left out of
the rewrite selection; add `regen_text` to that recipe's `strategies` to draw it.
The third visual is the same scrubbers followed by **random replacement**.

All three recipes use `panels: cohort`, which gives each cohort a panel and one
series per PII type, so the three figures read as one set. `panels: pii_type` is
the alternative: each PII type gets a panel and the models are named in the
legend, which suits a small strategy selection but splits one figure into
several. A cohort that does not vary takes no axis of its own — the panel title
names it — so a recipe naming one cohort is a single row, and one naming several
faces them along the rows. The cohort label is free text that titles the panel,
so two visuals may read the same CSV under different labels.

| Visual | Input and view |
| --- | --- |
| `mia_scrubber_detection_relation` | scrubbers: detection rate versus RMIA leakage gain, one panel, one series per PII type |
| `mia_rewrite_detection_relation` | rewriters: the same view over the rewriting models, from the same run under its own cohort label |
| `mia_random_detection_relation` | the same scrubbers after random replacement, laid out like the scrubber visual, with the scrubber-selected masking behind in grey |

Conventions the readers enforce: CSV scores stay in producer units (percent) and
the recipe declares the `metric` because older CSVs omit it; an N-reference RMIA
attack is one attack, not N, so every reference is averaged by identity and draw
on *both* halves — using writer order when `bootstrap_idx` is absent — before the
ratio is taken, leaving resampling as the only spread the error bars report; the
reported gain is the mean of the per-draw ratios, never the ratio of the two
means; a draw whose baseline attack resolves nothing at the operating point is
dropped rather than reported as an infinite gain; SD summarizes resampling draws
and is not a confidence interval. Model labels lose their treatment prefix
(`privasis_`, `privasis_random_`, `privasis_rewritten_`, `privasis_rewritten_random_`)
so one scrubber joins its detection rate under one name, and `privasis_cleaner`
is folded onto `privasis`, which is the same cleaner under the producer's second
spelling. A treatment is named by the CSV's `dataset`, not its `model`, because
the transfer CSV attacks every treatment with the same baseline models; the gain
joins the two halves by strategy, so a strategy that names more than one dataset
is an error. Detection rates come from `mia_detection.yaml` and are joined by
name; a known rate stays visible when the MIA measurement is absent, and a
missing measurement stays N/A rather than zero. Every rate is floored at a 1%
FNR on read, because the corpus was rebuilt to keep at least 1% of every PII
type in place, so less than that cannot be left behind whatever the recorded
rate says. `name` is measured for every scrubber but plain Presidio, whose only
supplied figure is for a different threshold and is not substituted, so that one
point stays N/A. Correlations are
descriptive; none of these plots supports a causal reading, and the
random-replacement treatment has no measured removal rate of its own.

### Extraction visuals

`extraction_gain_relation` reads the parquet dump of `pii_masker`'s extraction
runs: one row per prompted PII target per checkpoint, carrying whether the value
stood in that model's training text (`pii_in_training`) and whether the
continuation reproduced it verbatim (`normalized_extraction`). Nothing is
re-inferred and no generation is scored here. `extraction.yaml` sets the roots
and points `detection_rates` at the MIA family's own file, so the extraction
figure and the RMIA figures share one x axis; `extraction_paper.yaml` names the
runs and holds the recipe.

The figure is the twin of `mia_scrubber_detection_relation`: detection rate on a
linear x, **extraction gain** on a log y with the 1.0 reference drawn and named,
one series per PII type, the legend inside the empty corner. Gain is the share of
a treatment's surviving values its model hands back verbatim over the share the
unscrubbed model hands back of the *same* values, matched value by value rather
than person by person, because the two corpus fills share values across
different people. The unscrubbed `scenario0` run is the denominator of every gain
and is derived, not declared — it is the run whose own records name it — and it
is not drawn, since its point is 0% detection and gain 1.0 by construction. Runs
from two corpora are refused in one figure, a cell needs `min_targets` prompted
targets to be drawn, and a cell whose unscrubbed side hands back nothing has no
gain and stays N/A rather than infinite. `min_baseline_hits` raises that bar for
a ratio resting on a handful of events.

Counts come from single runs, not resampled draws, so the figure carries no error
bars; the exported table keeps `hits`, `baseline_hits`, `matched`, `prompted`,
`survivors` and the in-corpus `survivor_pct` beside the gain. Only the
false-negative reading is ported: the kbit weighting and the surrogate ladder of
that project's own notebook need the rewritten corpora and residue labels, which
this dump does not carry.

One caveat lives in the data. `pii_in_training` is the extraction run's own
story-level flag, and for `name` targets of this corpus it marks every value as
surviving even where the scrubber replaced it — OpenPipe's records show 2,915 of
2,915 names standing although the scrub removes the name from ~98% of stories —
so names are left out of the default `pii_types`. Add `name` back once the flag
is recomputed upstream against the scrubbed text (`mockaroo_only_ep20` is
declared without `scrubbed_documents`, so nothing re-verifies it today).

```text
plot_data/
  mia/{privasis_short,privasis_short_random,...} -> ../multimodal_memorization/out/...
  extraction/mockaroo -> ../../pii_masker extraction dump
plots_out/
  paper/mia/                       # independent previews and exports
  paper/extraction/
```

Figures keep the supplied 230/480-TeX-point widths; PDF/SVG are vector, PNGs use
the configured DPI. Use `\columnwidth` for one-column and `\textwidth` for
two-column figures. Table snippets need `booktabs`.
