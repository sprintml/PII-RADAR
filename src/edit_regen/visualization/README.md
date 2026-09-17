# Visualization: full reports and fast paper iterations

CPU-only figures and LaTeX tables from frozen evaluation artifacts. Nothing here
loads a checkpoint, tokenizer, training cache, GPU or W&B session. Four workflows:

| Workflow | Command | Reads | Writes |
| --- | --- | --- | --- |
| Report | `report` (alias `render`), `collect`, `validate`, `compile`, `check-output` | the verified `plot_data` snapshot | the complete suite under `plots_out/{vae,dm,regen}` |
| VAE paper visual | `paper --visual NAME` | selected snapshot slices, verified against `bundle.json` | one plot/table under `plots_out/paper/vae` |
| MIA paper visual | `paper --visual mia_NAME` | live symlinks under `plot_data/mia` | one plot/table under `plots_out/paper/mia` |
| DDIM paper visual | `paper --visual ddim_NAME` | live symlinks under `plot_data/ddim` | one plot/table under `plots_out/paper/ddim` |

```bash
uv sync --frozen --extra plots
python -m src.edit_regen.visualization collect            # once, then `collect --refresh` after new evaluations
python -m src.edit_regen.visualization report --audit-report
python -m src.edit_regen.visualization compile --tex-engine .cache/paper_tools/tectonic   # optional table books
python -m src.edit_regen.visualization paper --list-visuals
python -m src.edit_regen.visualization paper --visual global_format --watch
python -m src.edit_regen.visualization paper --visual mia_rmia_detection_relation --kind both --formats png pdf svg
python -m src.edit_regen.visualization paper --visual ddim_fields --watch
python -m pytest -q tests/test_visualization.py tests/test_paper_visualization.py tests/test_mia_visualization.py tests/test_ddim_visualization.py
```

## Module map

| File | Role |
| --- | --- |
| `data.py` | `collect` snapshot, `Bundle`, `load_bundle`, `validate_bundle` (report inputs) |
| `style.py` | palette, typography, markers and shared axes helpers ported from `sources/plot_utils.py` (keep in sync) |
| `export.py` | `Writer`: figures, tables, captions, review books, manifests for the report |
| `vae.py`, `tables.py`, `downstream.py` | report figures and tables (one training lineage; historical DM/ReGen PoC mockups) |
| `audit.py`, `quality.py` | independent check of the narrative report's numbers; optional PyMuPDF output QA |
| `paper.py` | single-visual framework: `PaperStyle`, `PaperTable`, `PaperPlot`, `LiveFiles` cache, `dot_rows`/`series_legend`, recipes, `render_one`, watch loop |
| `paper_vae.py` | `PaperData` and the five VAE visuals |
| `mia_data.py`, `mia.py` | `MIAData` readers for prepared pickles/RMIA CSVs, and the MIA visuals |
| `paper_ddim.py` | `DDIMData` reader for run histories, summaries and held-out evaluations, and the DDIM visuals |

Add a report figure with `Writer.figure` and a table with `Writer.table` so
captions, hashes, review books and indexes stay synchronized. Add a paper visual
as one `plot_NAME`/`table_NAME` pair in its family module, register it in that
module's `PLOTS`/`TABLES`, and give it a recipe entry.

## Paper visuals

Each visual is a plot/table pair sharing one data builder. Functions return
objects without writing; call `.save(...)` for the outputs you want. `.data` is
the exact displayed selection and `plot.table` the matching table. A plot writes
`NAME.png`, `NAME.csv`, `NAME.caption.txt` and `NAME.plot.json` (settings and
input/output hashes); table mode writes `NAME.tex`, a fast `NAME.table.png`
layout sketch (not a LaTeX rendering), the same CSV/caption and `NAME.table.json`.
Only requested formats are updated, so re-export PDF/SVG once parameters settle.

Recipes live in `config/visualization/vae_paper.yaml`, `mia_paper.yaml` and `ddim_paper.yaml`
(`shared` defaults, then one entry per visual; `kind`, `formats`, `digits` and
`style` are recognized everywhere). CLI `--kind`, `--formats`, `--dpi`, `--recipe`,
`--config`, `--data-root` and `--output` override them; `--output` is the exact
destination directory. `--watch` keeps data and imports warm, rerenders on recipe
or input changes every 0.2 s, and keeps the last preview after invalid YAML.
Restart after editing Python code or the catalog.

`PaperStyle` controls native `width_pt` (230 one column, 480 two), `height_in`
(`null` for row-aware automatic height), `font_size`, `marker_size`, `linewidth`,
preview `dpi`, `title`, `legend`, `annotate`, `xlim`, `ylim`, `sharex`, `sharey`,
`colors` and `labels`. Native widths are preserved on export; SVG text stays
editable and PDF fonts are embedded. Anything else is ordinary Matplotlib on the
returned figure and axes.

```python
from src.edit_regen.visualization.paper import PaperStyle
from src.edit_regen.visualization.paper_vae import PaperData, plot_global_format, table_global_format

data = PaperData()  # only the requested slices are read and hashed
plot = plot_global_format(
    data,
    fields=["passport", "national_id", "tax_id"],
    epoch=16,
    style=PaperStyle(width_pt=230, height_in=2.0),
)
plot.axes[0, 0].set_xlabel("Template match (%)")
plot.save("plots_out/paper/vae/my_format", formats=["png"])
plot.close()
table_global_format(data, fields=["passport", "national_id"]).save(
    "plots_out/paper/vae/my_table", digits=2, preview=True
)
```

### VAE visuals

`global_format`, `regional_format`, `relaxed_format`, `mode_concentration`,
`field_templates`. All share `fields`, `subsets`, `epoch` and `route` (default
`posterior_mean`); `fields: all` restores every identifier in source order.
`epoch` is always the configured cumulative epoch of `paper.yaml`. Defaults are
deliberate selections: five fields for the three format metrics, four for
concentration, and one field (`national_id`) for templates. Default field names
must be identifiers the schema still scores; a stale one fails at import.

- Format plots compare reconstruction with the same cohort's target inventory
  coverage; zero target coverage is drawn as N/A, not as model failure.
- Concentration shows the most common whole value's share (log axis) and the
  distinct/observed ratio; `mode_xlim`/`distinct_xlim` set the axes.
- `field_templates` defaults to `view: concentration`: mass in each
  distribution's own top-k templates, selected independently, with the observed
  value denominator unchanged. `view: templates` compares explicit templates (or
  the pooled target top-k); an entry absent from the truncated top-20 listing is
  N/A, never zero.

Fast mode verifies hashes and checkpoint bindings of the selected inputs only;
run `validate --audit-report` after collecting new data.

### MIA visuals

Ports of `multimodal_memorization/notebooks/scrub.ipynb` and `new_mias.ipynb`
reading the outputs of `prepare_reference_losses.py` and the
`eval_reference_pii_rmia*.py` scripts directly. `mia.yaml` sets the roots and the
detection-rate file; `mia_paper.yaml` holds the recipes. Inputs are selected by
recipe (`csvs`, `members_glob`, `members_globs`); each of those may name one
input or a list pooled into one panel, and new files under the live symlinks
appear immediately, with no collection step. Every visual relates PII
removal FNR (100 − detection TPR) to **leakage gain**.

Leakage gain is the attack on a treatment's own models divided by the attack on
the same leftover PII in the unscrubbed (`scenario0`) models, so 1.0 means a
treatment's residue is no more exposed than it would be with no scrubbing at
all. It is reported for whichever attack metric the recipe selects, so
`TPR@1%FPR`, `TPR@5%FPR` (the default) and `AUC` give different gains, and the
`*_by_metric` visuals show all three. Raw attack scores are never plotted; both
halves of the ratio stay in the exported table as `mia_pct`/`baseline_pct`.

The denominator is not declared in the recipe. For CSVs it is the
`*_scenario0_fn_raw.csv` sibling that `eval_reference_pii_rmia_privasis.py`
writes beside each `*_raw.csv`, whose models are always the baseline and whose
datasets name the treatment whose false negatives were attacked; both runs
bootstrap the same rows from the same seed, so the attacks divide draw for draw.
For pickles it is the `scenario0` member/non-member pair among the selected
globs, restricted to the strategy's own `(user_id, pii_type)` keys in the
strategy's row order, so one permutation draws the same PII from both. Deriving
the pair rather than declaring it makes it impossible to divide a treatment by
another run's baseline; the baseline is read whatever `strategies` selects for
display, and a glob that matches none of its pickles is an error.

Two splits share these implementations. The **tag** split compares scrubbers that
detect and mask PII with the same scrubbers followed by random replacement. The
**rewrite** split compares models that rewrite the document: ReGen, OpenPipe +
ReGen, Anonymizer 4B and PrivASIS, which rewrites as well and is therefore
pooled in from the scrubber CSV. `hide_detection` withholds a strategy's
detection rate from a visual without unloading it, and keeps PrivASIS out of the
tag split's panels. `hide_regen` (true by default) withholds ReGen's rows from a
rendered visual the same way; the rewrite recipes still attack and load them, so
`hide_regen: false` draws ReGen without any other change.

| Visual | Input and view |
| --- | --- |
| `mia_detection_by_reference` | pickles: detection FNR versus the loss attack's leakage gain, one panel per treatment and metric; `panels: reference` faces by target model index instead (plus the pooled `all`) |
| `mia_rmia_detection_relation` | CSVs, tag split: detection FNR versus RMIA leakage gain, one panel per treatment |
| `mia_rmia_detection_relation_by_metric` | the same, one column per metric |
| `mia_rewrite_detection_by_reference` | pickles, rewrite split: the same loss attack over the rewritten producers pooled with the PrivASIS cleaner |
| `mia_rewrite_detection_relation` | CSVs, rewrite split: detection FNR versus RMIA leakage gain in one panel, one series per PII type |
| `mia_rewrite_detection_relation_by_metric` | the same data faceted by metric and PII type, one series per model (`panels: pii_type`) |

Conventions the readers enforce: CSV scores stay in producer units (percent) and
the recipe declares the `metric` because older CSVs omit it; an N-reference RMIA
attack is one attack, not N, so every reference is averaged by identity and draw
on *both* halves — using writer order when `bootstrap_idx` is absent — before the
ratio is taken, leaving resampling as the only spread the error bars report; the
reported gain is the mean of the per-draw ratios, never the ratio of the two
means; a draw whose baseline attack resolves nothing at the operating point is
dropped rather than reported as an infinite gain; SD summarizes resampling draws
and is not a confidence interval. The per-reference rows of
`mia_detection_by_reference` are single-reference attacks and keep their own
spread, but its pooled `all` row is not their average: it pools inside each draw
like every other gain, so it carries no between-reference variance. A cohort may pool several CSVs that share a baseline: rows repeated
verbatim are counted once, and the same identity carrying different scores is an
error, never a silent average. Model labels lose their treatment prefix
(`privasis_`, `privasis_random_`, `privasis_rewritten_`) so one scrubber joins
its detection rate under one name; a treatment is named by the CSV's `dataset`,
not its `model`, because the transfer CSV attacks every treatment with the same
baseline models. Pickles may carry `pii_type` as a column or index level;
whole-text losses use `signal_column: all_token_losses` and have no PII key, so
they support no gain. Loss attacks sum tokens and treat `in_out == -1` as
membership. Detection rates come
from `mia_detection.yaml` and are joined by name; a known rate stays visible when
the MIA measurement is absent, and a missing measurement stays N/A rather than
zero. Correlations are descriptive; none of these plots supports a causal
reading, and the random-replacement treatment has no measured removal rate of
its own.

### DDIM visuals

Held-out generation audits (`python -m src.edit_regen.evaluate` for a `vae_profile_ddim`
checkpoint writes `heldout_profile_ddim_metrics.json`) and the trainer's per-step
`ddim_training_history.jsonl`, read live. `ddim.yaml` names each run once with its
`history`, `summary` and `evaluation` paths (all optional, at least one of history or
evaluation) and a `label`; every recipe takes `runs: all` (the runs that have the input the
visual needs) or an explicit list, and an explicit run lacking that input is an error.
Series are runs, colored in catalog order (override with `style.colors` keyed by run name),
reference marks are the held-out cohort, and a value the artifact does not define is N/A,
never zero. Setup on a new machine:

```bash
mkdir -p plot_data/ddim
ln -s ../../outputs/profile_ddim plot_data/ddim/outputs
ln -s ../../evaluation_outputs plot_data/ddim/evaluation
```

| Visual | Input and view |
| --- | --- |
| `ddim_summary` | evaluation: headline scalars (`metrics` from the scalar registry: latent fit, diversity, validity flags, layout adherence, schema-signature distance, collisions); `percent: true` draws rate metrics as rows of one panel, otherwise one panel per metric |
| `ddim_validity` | a second recipe of `ddim_summary`: the structural validity ladder |
| `ddim_fields` | evaluation: fields × `metrics` panels (presence with the reference cohort's presence as the mark; format, range, uniqueness, mode, entropy; value TV/JS/unseen mass by field type; string shape distances and length; numeric SMD and std ratio) |
| `ddim_field_distributions` | a second recipe of `ddim_fields` selecting the distance metrics |
| `ddim_dependencies` | evaluation: normalized mutual information of field pairs against the reference, and the joint total variation |
| `ddim_curves` | history: any keys (`metrics`) against `x: step|epoch`, one line per run, `smooth` rolling mean over the faint exact curve, `logy`, `percent`; the table summarizes and `.curves.csv` holds every point |
| `ddim_validation_curves`, `ddim_monitor_curves` | recipes of `ddim_curves` for the trainer's `eval_*` validation and the `ddim_monitor/*` decoded rates |
| `ddim_monitor_format` | history: per-field `ddim_monitor/format/{field}/{check}` rates at each run's latest monitor step as one heatmap per run; a history that predates the monitor shows "not recorded" |

Conventions the reader enforces: an evaluation must come from the `vae_profile_ddim`
evaluator with consistent profile denominators, and when the run also has a training
summary the evaluation's checkpoint hash must equal the summary's final checkpoint. The
trainer appends to one history file, so a resumed or restarted run rewrites overlapping
steps; the later-written value per step and metric wins and the number of superseded rows
is recorded in the table parameters and caption. A field metric the field's type does not
define, a reference the evaluator did not record, and a monitor key a run never logged are
N/A. `eval_sliced_wasserstein` (the trainer's small validation cohort) and the evaluation's
`sliced_wasserstein_128` (10,000 held-out rows) are different measurements and are never
drawn on one axis. A history line appended while it is being read raises "Input changed
while reading"; the watch loop simply retries.

## Report

The catalog (`config/visualization/paper.yaml`; `smaller_beta.yaml` keeps the
superseded 10M one-slot lineage) lists one continued-training lineage in stage
order. Each stage has a `label`, its cumulative `epoch`, a `phase` and its short `tag`
(consecutive stages sharing a phase get one tag in a row under the x ticks, with a
dotted rule at each change of phase, so grouping never costs space inside the axes),
a snapshot `directory`, a `checkpoint_prefix` and the evaluation `source` with a
`{subset}` placeholder.
`vae.title`, `vae.note` and `vae.epoch_label` feed the README, captions and axis
label. Whether a stage is variational comes from its manifest: autoencoder
evaluations have two routes and no posterior tables, and loading maps their
`deterministic`/`shuffled_deterministic` routes onto the posterior-mean and
shuffled routes (`data.ROUTE_ALIASES`), so mixed AE-to-VAE lineages are one
series; posterior views cover the variational stages only. Figures plot stages at
equal spacing labelled with cumulative epochs (`Bundle.x`), and a panel that only
applies to part of the lineage restricts its axis to those stages rather than
leaving blank space (`epoch_axis(positions=...)`). Two main figures carry the
result — `main/lineage` (value-token accuracy, canonical parse rate, aggregate
latent variance against the prior) and `main/identifiers` (per-field shape and
exact recovery at the final checkpoint) — with controls, per-field matrices,
posterior geometry and diversity in the appendix. The `dm`/`regen` mockup sections
render only when the catalog lists their sources.

`collect` copies only the catalog's listed evaluations (the metric CSVs and the
manifest per evaluation, optional downstream JSON files, context sources) and
converts the final retrieval probe from Arrow to CSV; nothing large is copied. It
refuses a changed existing input without `--refresh` and commits `bundle.json`
last, so `render`/`validate` reject partial or modified snapshots. Rendering
reads only `plot_data`; the directory can be copied to another machine.

```text
plot_data/
  bundle.json                      # destination hashes and original provenance
  vae/<stage directory>/{ours,mockaroo}/{manifest.json,metrics/*.csv}
  smaller_beta/                    # the superseded lineage's snapshot (smaller_beta.yaml)
  mia/{privasis,privasis_random,privasis_rewritten,...} -> ../multimodal_memorization/out/...
  ddim/{outputs,evaluation} -> ../../{outputs/profile_ddim,evaluation_outputs}
plots_out/
  README.md                        # start here
  paper/{vae,mia,ddim}/            # independent previews and exports
  vae/                             # README, main/, appendix/, tables/, figures.{pdf,tex}, tables.tex, manifest.json
  smaller_beta/{vae,dm,regen}/     # the superseded lineage's report
```

`validate` checks hashes, checkpoint bindings, protocol compatibility (same
cohort, seed, tokenizer and schema at every stage; the same latent geometry at
every variational stage), unique row identities, route/field coverage, matched
cohorts, token-weighted aggregates, validity counts, posterior variance
identities, checksum denominators and stable targets. `--audit-report` compares
the smaller-beta narrative report's numeric tables to the CSVs at their displayed
precision and writes `lineage_report_audit.json`; it applies to that catalog only. `check-output` (extra `plots-qa`) verifies output
hashes, native dimensions, editable SVG text, embedded fonts, text within page
bounds and TeX diagnostics.

Figures keep the supplied 230/480-TeX-point widths; PDF/SVG are vector, PNGs use
the configured DPI. `figures.tex` paths are relative to `plots_out`; use
`\columnwidth` for one-column and `\textwidth` for two-column figures. Main table
snippets need `booktabs`; appendix snippets also need `longtable`. The table-book
wrapper uses DejaVu fonts via `fontspec`.

## Scientific interpretation

- The VAE is evaluated on reconstruction of encoded held-out profiles. Diversity
  across profiles is not evidence of unconditional generation, prior sample
  quality, non-memorization, privacy, or a matched LM/Faker comparison.
- Format ceilings are measured targets: zero inventory coverage is unavailable,
  not a zero score. Templates measure character-class shape, not semantic
  validity; exact recovery is whole-value equality, separate from token accuracy.
- Effective support is `exp(entropy)`; matching the target's support does not
  establish distributional equality. Mode share and distinct counts show the
  remaining concentration.
- Aggregate variance uses the law of total variance and does not establish
  joint Gaussianity; posterior draws perturb one model and are not seeds.
- Consecutive stages change more than one factor (training subset, objective,
  beta, or an auxiliary loss), so stage-to-stage differences are not ablations.
- Checksum rates divide by checkable values; Wilson bars are descriptive.
  Posterior draws are perturbations of one model, not independent runs; the
  retrieval probe holds 32 equal-length profiles.
- The DM and ReGen PoCs use different, earlier checkpoints and datasets. Their
  protocol tables say "Not evaluated"; no synthetic results are inserted.
- DDIM samples are conditioned on each held-out row's field layout and length, so
  decoded-structure rates favor the sampler and are not unconditional sample quality;
  uniqueness is not novelty against training data (no collision index was run), and
  marginal latent fit does not establish joint or layout-conditional fit.
