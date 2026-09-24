# Visualization: fast paper iterations

CPU-only figures from evaluation outputs. Nothing here loads a checkpoint,
tokenizer, training cache, GPU or W&B session. A visual is a PNG and a PDF and
nothing else.

| Workflow | Command | Reads | Writes |
| --- | --- | --- | --- |
| MIA paper visual | `paper --visual mia_NAME`, or `paper` for all | live symlinks under `plot_data/mia` | one figure under `plots_out/paper/mia` |
| Extraction paper visual | `paper --visual extraction_NAME`, or `paper` for all | live symlinks under `plot_data/extraction` | one figure under `plots_out/paper/extraction` |
| MIA exploration plot | `paper --family mia_explore` | live symlinks under `plot_data/mia` | one grid per cohort under `plots_out/explore/mia` |

```bash
uv sync --frozen --extra plots
python -m src.edit_regen.visualization paper --list-visuals
python -m src.edit_regen.visualization paper --visual mia_scrubber_detection_relation --formats png pdf
python -m src.edit_regen.visualization paper --visual mia_rewrite_detection_relation --watch
python -m src.edit_regen.visualization paper --visual extraction_scrubber_gain_relation --formats png pdf
python -m src.edit_regen.visualization paper            # every visual of every family
python -m src.edit_regen.visualization paper --family mia --watch   # one family, whole
python -m pytest -q tests/test_mia_visualization.py
```

## Module map

| File | Role |
| --- | --- |
| `data.py` | repository root and `DataError` |
| `style.py` | palette, typography, markers and shared axes helpers ported from `sources/plot_utils.py` (keep in sync) |
| `paper.py` | single-visual framework: `PaperStyle`, `PaperTable`, `PaperPlot`, `LiveFiles` cache, `dot_rows`/`series_legend`, recipes, `render_one`, watch loop |
| `mia_data.py`, `mia.py` | `MIAData` readers for the RMIA CSVs, and the MIA visuals |
| `extraction.py` | `ExtractionData` reader for pii_masker's extraction records, and the extraction visuals |

Add a paper visual as one `plot_NAME`/`table_NAME` pair in its family module,
register the plot in that module's `PLOTS`, and give it a recipe entry. The
`table_NAME` half is the data builder the plot draws from, not an output of its
own.

## Paper visuals

Each visual is a plot and the table that feeds it, sharing one data builder.
Functions return objects without writing; call `.save(...)` for the formats you
want. `.data` is the exact displayed selection and `plot.table` the object it was
selected into — a container, queried in tests and notebooks, never written to
disk. A render writes `NAME.png` and `NAME.pdf` and nothing beside them: no CSV,
no caption file, no provenance JSON, no LaTeX. `formats` selects which of the two
are refreshed, so re-export the PDF once parameters settle; any other extension
is refused.

Recipes live in `config/visualization/mia_paper.yaml` (`shared` defaults, then
one entry per visual; `formats` and `style` are recognized everywhere). CLI
`--formats`, `--dpi`, `--recipe`, `--config`,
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
what each panel holds. Native widths are preserved on export and PDF fonts are
embedded. Anything else is ordinary Matplotlib on the returned figure and axes.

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
`MIA Leakage Gain`. No visual sweeps several metrics. Raw attack scores are never
plotted; both halves of the ratio stay on the table object as
`mia_pct`/`baseline_pct`.

The denominator is not declared per treatment. It is the `*_fn_raw.csv` sibling
that `eval_reference_pii_rmia_privasis.py` writes beside each `*_raw.csv`, whose
models are always the baseline and whose datasets name the treatment whose false
negatives were attacked; both runs bootstrap the same rows from the same seed, so
the attacks divide draw for draw. Deriving the pair rather than declaring it
makes it impossible to divide a treatment by another run's baseline by accident.
The producer spells its baseline into that name and the spelling followed the
models: the privasis runs wrote the bare strategy (`_scenario0_fn_raw.csv`), the
nemotron runs the model name (`_nemotron_scenario0_fn_raw.csv`). Both candidates
come from the run's own baseline rows, so the sibling is still found rather than
declared.

A run that trained no unscrubbed arm is the one exception, and it says so:
`unscrubbed_from` names the run that lends it one. Random replacement has no
`scenario0` of its own — replacing every PII is not the absence of scrubbing — so
both its `scenario0` point and the denominator of every gain come from the
scrubber run. That run resampled its own false negatives, so a borrowed
denominator is a ratio of attacks on same-sized leftover sets of the same
scrubber, not a draw-for-draw pairing; the caption says so on every visual that
uses one. A run that has its own `scenario0` is refused a borrow. The older
privasis random run is the one that needs this; the nemotron one carries its
own.

`reference` names a cohort to read a figure against rather than to draw: it is
summarised exactly like `csvs` but plotted behind every panel as open grey
markers, same marker shape, no error bars. It claims no panel and no row of its
own — only the `csvs` cohorts do — and it joins the legend under its own label,
which replaces the PII-type heading, since the entries are then no longer all
PII types. Its rows stay on the table object under `layer: reference`. The
random visual uses it to put the scrubber run behind: both arms mask the same
share of each PII type, and the recorded rate is the scrubber's either way, so a
pair shares one vertical. The grey marker is the scrubber's own choice of which
PII to mask and the coloured one is the same share masked at random, so the
distance between them is what that choice bought.
A reference label that collides with a drawn cohort's is refused.

Three visuals share one implementation, differing only in the cohort their
`csvs` names and the `strategies` they select. Two read the **nemotron** run,
which is the paper's: its **scrubbers**, which detect and mask PII, are OpenPipe,
PIIRanha, Presidio and the privacy filter, and its **rewriters**, which rewrite
the document instead, are OpenPipe Rewrite, the PrivASIS cleaner in both sizes
and Anonymizer 4B. ReGen is not drawn on either corpus: the nemotron run trained
`regen_lora_2x` and the privasis run that and `regen_text`, all three are rated,
and none is named in a `strategies` list — these figures are the baselines, and
putting ReGen back is one name in the recipe. PrivASIS counts as a rewriter
rather than a scrubber because it deletes the span it detects instead of leaving
a typed mask. Anonymizer 0.6B has a measured removal rate on that corpus but no
model trained on it, and the 4B cleaner's `_replace` rate never will have one, so
no attack joins either. The third visual is the same nemotron scrubbers
followed by **random replacement** (`nemotron_short_random`), which carries its
own unscrubbed arm and transfer attack and reads the scrubbers' own rates. That
run also trained the rewriters' random twins and ReGen's, none of them drawn.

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
| `mia_scrubber_detection_relation` | nemotron scrubbers: detection rate versus RMIA leakage gain, one panel, one series per PII type |
| `mia_rewrite_detection_relation` | nemotron rewriters: the same view over the rewriting models, from the same run under its own cohort label |
| `mia_random_detection_relation` | nemotron scrubbers after random replacement, laid out like the scrubber visual, with the scrubber-selected masking behind in grey |
| `mia_rewrite_random_detection_relation` | nemotron rewriters' random twins in colour, the rewriters themselves behind in grey, paired at each rewriter's detection rate |
| `mia_joint_detection_relation` | nemotron scrubbers and rewriters together in one panel |
| `mia_joint_random_detection_relation` | every scrubber's and rewriter's random twin in colour, the treatment's own selection behind in grey ("Scrubber Selection") on the same vertical |
| `mia_rewrite_vs_scrubber_detection_relation` | nemotron rewriters in colour with the scrubbers behind in grey, each at its own detection rate; `reference_strategies` lets the grey layer select other treatments than the coloured one |
| `mia_openpipe_detection_relation` | OpenPipe Rewrite against OpenPipe Mask, its own scrub, with `style.color_by: strategy`: one fixed colour per model, the PII types told apart by marker shape alone |

Conventions the readers enforce: CSV scores stay in producer units (percent) and
the recipe declares the `metric` because older CSVs omit it; an N-reference RMIA
attack is one attack, not N, so every reference is averaged by identity and draw
on *both* halves — using writer order when `bootstrap_idx` is absent — before the
ratio is taken, leaving resampling as the only spread the error bars report; the
reported gain is the mean of the per-draw ratios, never the ratio of the two
means; a draw whose baseline attack resolves nothing at the operating point is
dropped rather than reported as an infinite gain; SD summarizes resampling draws
and is not a confidence interval. Model labels lose their treatment prefix
(`privasis_`, `privasis_random_`, `privasis_rewritten_`, `privasis_rewritten_random_`,
`nemotron_`, `nemotron_random_`)
so one scrubber joins its detection rate under one name, and `privasis_cleaner`
is folded onto `privasis`, which is the same cleaner under the producer's second
spelling. A model name also carries the corpus it was trained on (`privasis_`,
`nemotron_`), and that is half the key of a detection rate: one scrubber removes
a different share of each corpus, so `mia_detection.yaml` is keyed by corpus
first and the tables cannot cross. The corpus belongs to the run, so it is filled
from the cohort rather than the row — a grid row no attack reached still joins
its corpus's rate — and a cohort whose models span two corpora is refused,
including through a borrowed unscrubbed arm, because a gain has to divide by an
arm trained on the same documents. One parser reads that file for both the MIA
and the extraction family, so its shape cannot change under one of them only.
A treatment is named by the CSV's `dataset`, not its `model`, because
the transfer CSV attacks every treatment with the same baseline models; the gain
joins the two halves by strategy, so a strategy that names more than one dataset
is an error. Detection rates come from `mia_detection.yaml` and are joined by
name; a known rate stays visible when the MIA measurement is absent, and a
missing measurement stays N/A rather than zero. Every rate is floored at a 1%
FNR on read, because the corpus was rebuilt to keep at least 1% of every PII
type in place, so less than that cannot be left behind whatever the recorded
rate says. Both corpora's Presidio columns are a threshold rather than the
default, and not the same one: the nemotron corpus supplied only `presidio_t07`,
and the privasis corpus supplied its own thresholds with the t07 figure for
`name` alone. Correlations are
descriptive; none of these plots supports a causal reading, and the
random-replacement treatment has no measured removal rate of its own.

### InforMIA visuals

The `informia` family draws every MIA paper figure, named `informia_*` instead of `mia_*`, from
the InforMIA CSVs. It reuses the MIA module under its own
catalog (`informia.yaml`, data root `plot_data/informia`) and recipe (`informia_paper.yaml`), and it
renders to `plots_out/paper/informia`. Its exploration twins
(`explore_informia_*`; recipe `informia_explore.yaml`) render to
`plots_out/explore/informia`.

### Merged-PII figures

`merge_pii: true` (a table option of both families) averages each treatment's gain, raw rates and
detection rate over the selected PII types, arithmetically. It gives one point per treatment, and
the series become the rewriters, in the MIA family's order so a model keeps its marker in both. A treatment missing any type's value is N/A rather than averaged over fewer types;
MIA bars combine the per-type SDs as a mean's. `mia_all_pii.yaml` and `extraction_all_pii.yaml`
(families `mia_all_pii`, `extraction_all_pii`) draw the masked-vs-rewrite comparison this way into
`plots_out/paper/all_pii`: `style.color_by: layer` colours the rewrites and their masked twins, and
each pair shares one marker (the `twin` column; `twins` pairs OpenPipe's scrub with its rewrite).

### Combined figures

The `combined` family (`combined.py`, recipe `combined_paper.yaml`, output `plots_out/paper/combined`)
lays other families' single-panel visuals out in one row, each drawn from its own recipe entry
with its own y scale, and merges their legends into one above the row.
`combined_informia_extraction_joint` puts `informia_joint_random_detection_relation` beside
`extraction_joint_gain_relation`; `combined_mia_extraction_masked_rewrite` puts the RMIA and extraction
masked-vs-rewrite figures side by side.

### MIA exploration plots

Not paper figures: `explore_mia_{scrubber,rewrite,random,rewrite_random}` are
the paper's MIA cohorts, and `explore_mia_regen` ReGen on its own, as a grid, one column per RMIA metric (AUC, TPR@1%FPR,
TPR@5%FPR) and one row per y quantity, from `mia_explore.yaml` into
`plots_out/explore/mia`. They are the paper implementation with two knobs the
paper recipe leaves at their defaults: `metric` may be a list, and `quantities`
picks the rows, which are `gain`, `attack` (the raw attack on the treatment's
own models, in the metric's units) and `baseline` (the raw attack on the same
leftover PII in the unscrubbed models, the gain's denominator). Raw rows mark
chance with a dotted line, AUC 50 and TPR@x%FPR x, since only the gain has an
unscrubbed level of 1.0; they are linear whatever the recipe's `yscale`, and
every panel is scaled to its own points. scenario0 is selected, so its raw
attack stands at 0% detection. A family is a data source, a registry, a recipe
and an output directory, so the exploration set is a family of its own over the
MIA module's `EXPLORE_PLOTS`.

`explore_extraction_regen` (from `extraction_explore.yaml` into
`plots_out/explore/extraction`) is the extraction twin of `explore_mia_regen`:
one row of panels, `quantities` being `gain`, `attack` (the treatment's verbatim
rate on its leftover PII) and `baseline` (the unscrubbed model's rate on the same
values). A verbatim panel keeps a cell whose gain is undefined, such as ReGen's
card numbers, which the unscrubbed model never returns.

### Extraction visuals

`extraction_scrubber_gain_relation` and `extraction_rewrite_gain_relation` read
the parquet dump of `pii_masker`'s extraction
runs: one row per prompted PII target per checkpoint, carrying whether the value
stood in that model's training text (`pii_in_training`) and whether the
continuation reproduced it verbatim (`normalized_extraction`). Nothing is
re-inferred and no generation is scored here. `extraction.yaml` sets the roots
and points `detection_rates` at the MIA family's own file, so the extraction
figure and the RMIA figures share one x axis; `extraction_paper.yaml` names the
runs and holds the recipe. Those runs are the nemotron-trained cohort, the same eight
treatments the MIA scrubber and rewrite visuals attack, in the same two
cohorts: OpenPipe, PIIRanha, Presidio and the privacy filter mask; OpenPipe +
ReGen, the two PrivASIS cleaners and Anonymizer 4B rewrite. Both recipe entries
list the unscrubbed run, because each figure divides by the arm of its own
corpus. ReGen is left out here as it is there, and
its run is in the dump, so one line of the recipe draws it. `privasis_cleaner`
is folded onto `privasis` on the way in, the same fold the MIA family applies to
a model name, so one treatment keeps one name across the two families.

`extraction_openpipe_gain_relation` is the twin of
`mia_openpipe_detection_relation`, drawn the same way. `color_by: strategy`
(a `PaperStyle` knob, default `series`) colours by model in both families and
drops the grey backdrop.

A third, `extraction_rewrite_vs_scrubber_gain_relation`, is the twin of
`mia_rewrite_vs_scrubber_detection_relation`: the rewriters in colour and the
scrubbers behind them in open grey, each at its own detection rate. The recipe's
`reference` maps one label to further runs of the same corpus; they divide by
the same unscrubbed run, are kept in the table under `layer: reference`, and a
strategy may not be in both layers. Its legend sits above the panel, because
Presidio's IPv4 fills the corner the other two leave empty. A fourth,
`extraction_joint_gain_relation`, draws all eight treatments in one panel, the
twin of `mia_joint_random_detection_relation` without its grey layer, since the
extraction dump has no random-replacement runs.

The two figures are the twins of `mia_scrubber_detection_relation` and
`mia_rewrite_detection_relation`, and split the same cohort the same way — one
implementation under two recipe names, as the MIA visuals are: detection rate on a
linear x, **extraction gain** on a log y with the 1.0 reference drawn and named,
one series per PII type, the legend inside the empty corner. Gain is the share of
a treatment's surviving values its model hands back verbatim over the share the
unscrubbed model hands back of the *same* values, matched value by value rather
than person by person, because the two corpus fills share values across
different people. A detection rate joins by corpus as well as by strategy, and
the corpus is the one the dump itself names in `dataset`, so the figure reads the
half of `mia_detection.yaml` that was measured on the models it draws. The
unscrubbed `scenario0` run is the denominator of every gain
and is derived, not declared — it is the run whose own records name it — and it
is not drawn, since its point is 0% detection and gain 1.0 by construction. Runs
from two corpora are refused in one figure, a cell needs `min_targets` prompted
targets to be drawn, and a cell whose unscrubbed side hands back nothing has no
gain and stays N/A rather than infinite. `min_baseline_hits` raises that bar for
a ratio resting on a handful of events.

Counts come from single runs, not resampled draws, so the figure carries no error
bars; the table object keeps `hits`, `baseline_hits`, `matched`, `prompted`,
`survivors` and the in-corpus `survivor_pct` beside the gain. Only the
false-negative reading is ported: the kbit weighting and the surrogate ladder of
that project's own notebook need the rewritten corpora and residue labels, which
this dump does not carry.

Names are left out of the default `pii_types`, for a reason that differs by
corpus. On the nemotron dump the survivor flag agrees with the recorded rates —
PIIRanha leaves 24.9% of names standing against a recorded 27.85% FNR — but the
unscrubbed model hands back only 13 of 2,915 prompted names, so every name cell
would rest on a denominator of two hits or fewer. On the older mockaroo dump the
flag itself is wrong: it is that run's story-level flag and marks every value as
surviving even where the scrubber replaced it (OpenPipe shows 2,915 of 2,915
names standing although the scrub removes the name from ~98% of stories), and
`mockaroo_only_ep20` is declared without `scrubbed_documents`, so nothing
re-verifies it today. Thin denominators are the general case of the first
reason: among the drawn cells the thinnest is PIIRanha's e-mail, whose unscrubbed
side hands back nine hits, and ReGen's would be thinner still — 0 credit-card, 4
e-mail and 6 IP — if the recipe drew it.

```text
plot_data/
  mia/{nemotron_short,nemotron_short_random,privasis_short,privasis_short_random,...} -> ../multimodal_memorization/out/...
  extraction/{nemotron,mockaroo} -> ../../pii_masker extraction dump
plots_out/
  paper/mia/                       # independent previews and exports
  paper/extraction/
```

Figures keep the supplied 230/480-TeX-point widths; the PDF is vector and the
PNG uses the configured DPI. Use `\columnwidth` for one-column and `\textwidth`
for two-column figures.
