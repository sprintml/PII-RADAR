# Visualization: full reports and fast paper iterations

This CPU-only module renders the complete `10M_vae_smaller_beta` reconstruction
lineage, plus explicitly labeled historical DM and ReGen PoC mockups. It does
not load a checkpoint, tokenizer, training cache, GPU, or W&B session to render.
There are three independent workflows:

- `report` retains the comprehensive suite under `plots_out/{vae,dm,regen}`.
  The existing `render` command is an unchanged alias for this mode.
- `paper` renders **one** tunable plot/table under `plots_out/paper/vae`, without
  touching the report gallery, manifests, review books, or other visuals.
- `paper --visual mia_NAME` renders one MIA visual under `plots_out/paper/mia`
  from live symlinks to processed reference-loss pickles or RMIA CSVs.

## MIA plots from prepared reference outputs

The MIA figures port the analysis in
`multimodal_memorization/notebooks/scrub.ipynb` and the prepared-data comparisons
in `new_mias.ipynb` (cells 2–41) into the same editable Matplotlib
and recipe/watch loop. They read the outputs of `prepare_reference_losses.py`,
`eval_reference_pii_rmia.py` and `eval_reference_pii_rmia_privasis.py` directly.
No upstream Python imports, raw inference CSVs, training or W&B access are needed.

```bash
python -m src.edit_regen.visualization paper --visual mia_redaction --watch
python -m src.edit_regen.visualization paper --visual mia_scrubbers
python -m src.edit_regen.visualization paper --visual mia_loss_attack
python -m src.edit_regen.visualization paper --visual mia_detection_relation
python -m src.edit_regen.visualization paper --visual mia_rmia_comparison
python -m src.edit_regen.visualization paper --visual mia_language_losses
python -m src.edit_regen.visualization paper --visual mia_membership_losses
python -m src.edit_regen.visualization paper --visual mia_loss_differences
python -m src.edit_regen.visualization paper --visual mia_scrubbers --kind both --formats png pdf svg
```

`config/visualization/mia_paper.yaml` selects the input, PII types, strategies,
metric, reference count, subsampling protocol and appearance for each visual.
`mia.yaml` selects the data/output roots and the detection-rate file. These
defaults are selected automatically for names beginning with `mia_`.
`--config`, `--recipe`, `--data-root` and `--output` override them as in VAE mode.
Every plot writes its exact aggregate CSV, caption, input hashes and settings.
Distribution plots also write `.density.csv` with the actual KDE coordinates.
`--kind table` produces the matching LaTeX snippet and a table preview.

| Visual | Input and view |
| --- | --- |
| `mia_redaction` | RMIA CSV: mean ± SD against protection percentage, per PII type; optional adjacent-reference pair pooling. |
| `mia_scrubbers` | RMIA CSV: scrubber heatmap, optionally beside the notebook's measured detection TPRs. |
| `mia_loss_attack` | Prepared pickles: negative summed-loss attack, summarized over reference/resampling draws. |
| `mia_detection_relation` | Prepared pickles: detection TPR versus loss-attack AUC (or selected TPR), per PII type or reference, with descriptive Pearson correlations. |
| `mia_rmia_comparison` | CSVs: scrubbers and random replacement side by side, with a shared percentage scale. |
| `mia_rmia_detection_relation` | CSVs: detection TPR versus RMIA, one panel per treatment, joined by strategy and PII type. |
| `mia_loss_comparison` | Pickles: full-cohort loss attacks for scrubbers versus random replacement, averaged across references without subsampling. |
| `mia_language_losses` | Pickles: P4Ms/DE/JA loss distributions, averaging tokens and out references as in notebook cell 3. |
| `mia_scrubber_losses` | Pickles: scrubbed versus random loss distributions; defaults to OpenPipe and mean in-reference summed loss. |
| `mia_membership_losses` | Pickles: member/non-member loss distributions for a selected reference, with full-cohort attack scores. |
| `mia_loss_differences` | Pickles: L_in/L_out/signed-reference-loss changes; defaults to matched samples at 0%, 50%, and 95% redaction. |

For notebook use, reuse a `MIAData` instance; numeric pickle projections and
resampled attack results stay cached across figures and recipe edits:

```python
from src.edit_regen.visualization.mia import plot_mia_redaction, plot_mia_scrubbers
from src.edit_regen.visualization.mia_data import MIAData

data = MIAData()
plot = plot_mia_redaction(
    data,
    csv="onion_w_benign/reference_pii_losses/olmo_rmia_4refs_raw.csv",
    pii_types=["email", "phone_number"],
    strategies=["redacted", "shuffle"],  # also retain the 0% baseline
)
plot.save("plots_out/paper/mia/olmo_comparison", formats=["png", "pdf"])
plot.close()

plot = plot_mia_scrubbers(
    data,
    csv="privasis_random/reference_pii_losses/privasis_rmia_4refs_raw.csv",
    show_detection=False,
)
plot.save("plots_out/paper/mia/random_comparison")
plot.close()
```

The live directories are `plot_data/mia/{onion_w_benign,onion_pretrain,privasis,
privasis_random,scrub_txt}`. Each is a relative symlink to the same method under
`../multimodal_memorization/out/`, exposing both `reference_pii_losses` and
`reference_losses`. New CSVs, models and pickles in those method directories
appear immediately. Change a recipe's `csv`, `csvs`, `members_glob`,
`members_globs`, or `cohorts` to select them;
there is no collection or snapshot-refresh step. Another method can be added
with another directory symlink. MIA shares the `plot_data` root with the existing
VAE snapshot, but uses its own live `mia/` subtree; the VAE snapshot remains unchanged.

The CSV reader accepts the scripts' five-column layout and newer CSVs with
`bootstrap_idx`. It retains producer score units (percent). Set `metric` to the
metric passed to the producing script: older CSVs do not identify it. Pair
pooling matches adjacent references by model/dataset/PII/resample identity;
without explicit resample IDs it uses the writer's sequential order within each
reference group. Preserve that order when editing old CSVs. SD summarizes the
observed reference/resampling draws; it is not a confidence interval or a count
of independent model runs. Different CSVs/reference counts are selected
explicitly, never silently concatenated.

The pickle reader supports a `pii_type` column or index level, both `user_id`
and `original_idx` identities, and a selectable signal column. Use
`signal_column: all_token_losses` and `pii_types: all` for prepared whole-text
losses; data without a PII type is labeled `all_tokens`. Loss attacks sum token
losses and use `in_out == -1` for membership. `mia_loss_attack` and
`mia_detection_relation` reproduce the notebook's seeded 95% subsampling
without replacement. These are the notebook's **loss attack**; the
RMIA CSVs already contain the separate reference-ratio attack. No RMIA inference
is rerun. One-class loss draws are N/A; successful and total draw counts are
retained. `num_refs`, `resamples`, `sample_fraction`, `seed`, and `exclude` are
configurable. The default resampled loss recipes retain the notebook's explicit
`presidio/public_ipv4` exclusion; set `exclude: {}` to include those measurements.

The `new_mias.ipynb` distribution and difference recipes use a `cohorts` mapping
from display labels to explicit file paths. Each value can be a member/non-member
pair, a single split, or one combined pickle from `prepare_reference_losses.py`.
Files are used exactly once, with no implicit counterpart added. The language
recipe intentionally uses only the member files. KDEs use Scott bandwidth;
`bandwidth_adjust`, `grid_size`, `cut`, and the usual style options are editable.
Missing groups remain N/A, and constant/singleton groups have a vertical marker.

`mia_loss_differences` matches `(user_id, pii_type)` or `(original_idx, pii_type)`
on the intersection of each configured pair. It rejects duplicate IDs and
different reference membership masks. Its CSV reports matched and original
cohort counts. Tokens are summed before averaging in/out references. The signed
reference statistic uses `lr_reduction: sum` for the redaction comparison
(cell 41), and `mean` for scrubber comparisons (cells 21/36). L_in/L_out changes
are before minus after; `lr_direction` explicitly controls the signed statistic.
Use `matched: false`, `lr_reduction: mean`, and
`lr_direction: before_minus_after` for the notebook's differences between whole
scrubber and random cohort means. Unmatched comparisons have no per-sample SD.
For example, select the desired baseline/scrubbed files in `cohorts` and set
`comparisons: {OpenPipe: [Baseline, Scrubbed]}` to reproduce cell 36. Sample IDs
are used internally; exports contain aggregate statistics and curve coordinates.

The detection rates are transcribed, with provenance, into `mia_detection.yaml`
from notebook cell 5. Update that file when new rates are measured. Joins use
scrubber and PII names, not array positions. A known detection rate remains
visible when the corresponding MIA measurement is absent. Unknown detection
rates stay N/A. The correlation figures correctly label AUC when AUC is selected
and label the horizontal axis as detection TPR, rather than an assumed fraction
of training data removed. No causal interpretation follows from these plots.
The random comparison retains `privasis_cleaner` as its own producer identity;
it is not silently merged with `privasis`. The two-treatment RMIA scatter uses
the scrubber's detection measurement for each named strategy, not an inferred
measurement of how much data random replacement removed.

The watcher notices recipe edits, changes to selected live inputs, detection-rate
updates and new matching pickle pairs. Invalid or partially written inputs keep
the last successful preview. Restart after changing Python code or the catalog.

```bash
python -m pytest -q tests/test_mia_visualization.py tests/test_paper_visualization.py
```

## Fast paper loop

```bash
# Edit config/visualization/vae_paper.yaml and save; just this PNG updates.
python -m src.edit_regen.visualization paper --visual global_format --watch

# One-shot preview, table preview, or final vector export.
python -m src.edit_regen.visualization paper --visual mode_concentration
python -m src.edit_regen.visualization paper --visual regional_format --kind table
python -m src.edit_regen.visualization paper --visual relaxed_format --kind both --formats pdf svg png --dpi 300
python -m src.edit_regen.visualization paper --visual templates_mac_address
python -m src.edit_regen.visualization paper --list-visuals
```

The five names are `global_format`, `regional_format`, `relaxed_format`,
`mode_concentration`, and `templates_mac_address`. Each has its own `plot_NAME`
and `table_NAME` function in `paper.py`. Each recipe's `kind` can be `plot`,
`table`, or `both`. CLI `--kind`, `--formats` and `--dpi` override the recipe.
`--recipe PATH` selects a custom recipe; `--output DIR` is the exact destination
for the selected visual, not a new report root. `--config` still selects the
input catalog and `--data-root` still selects the isolated snapshot.

Preview defaults are PNG at 120 DPI; there is no PDF book, TeX compilation,
report-wide audit or per-profile loading on this path. A plot writes `NAME.png`,
exact selected `NAME.csv`, `NAME.caption.txt`, and `NAME.plot.json` (settings and
input/output hashes). Table mode writes `NAME.tex`, a fast `NAME.table.png`
typography/layout sketch, the same exact CSV/caption, and `NAME.table.json`.
The PNG table sketch is not a pixel-identical LaTeX rendering; compile the TeX
in your paper for final layout. It intentionally doesn't need a TeX process
in the tuning loop. Plot and table PNGs never overwrite each other. Only requested
formats are updated: an existing PDF/SVG stays unchanged during PNG-only tuning,
so re-export the vector formats once the parameters are settled.

The watcher keeps imports and verified CSV frames in memory, checks changes
every 0.2 seconds, and preserves the last preview after invalid YAML. It watches
the recipe and selected input files, not Python source. Restart after editing
plotting code or the input catalog; ordinary recipe edits need no restart.
Use Ctrl-C to stop. In a notebook, reuse a `PaperData` object:

```python
from src.edit_regen.visualization.paper import (
    PaperData,
    PaperStyle,
    plot_global_format,
    table_global_format,
)

data = PaperData()  # only the first requested metric slices are read/hashed
plot = plot_global_format(
    data,
    fields=["passport", "iban", "mac_address"],
    subsets=["ours", "mockaroo"],
    epoch=16,
    style=PaperStyle(width_pt=230, height_in=2.0, font_size=8),
)
plot.axes[0, 0].set_xlabel("Template match (%)")  # ordinary editable Matplotlib
plot.save("plots_out/paper/vae/my_format", formats=["png"])
# display(plot.figure) in a notebook, or open the PNG in your editor
plot.close()

table = table_global_format(data, fields=["passport", "iban"], epoch=16)
table.save("plots_out/paper/vae/my_table", digits=2, preview=True)
```

The three format interfaces share `fields`, `subsets`, `epoch`, and `route`
(default `posterior_mean`); their plots additionally accept `style` and
`show_target`. Mode concentration accepts the same selection plus `mode_xlim`
and `distinct_xlim` on the plot. `fields="all"` restores all fields, in source
order. `epoch` always means the configured cumulative epoch (3, 6, 8, 11, 14,
15 or 16), not the directory label. Functions return objects without writing;
call `.save(...)` only for the outputs you want. `.data` is the exact displayed
selection, and `plot.table` provides a matching table without recomputing it.

`PaperStyle` controls native `width_pt`, `height_in`, `font_size`, `marker_size`,
`linewidth`, preview `dpi`, `title`, `legend`, `annotate`, `colors` and field
`labels`. `xlim` controls format/MAC axes (the log-mode axis in concentration).
Mode concentration defaults to two columns, the others to one. Native widths
are preserved on export; SVG text stays editable and PDF fonts are embedded.
You can change anything else directly through the returned Figure/Axes.
Set `height_in: null` for automatic row-aware height when changing the field
count substantially (for example, `fields: all`). MAC concentration colors can
also be overridden by distribution label, such as `colors: {'Epoch 3': '#CE123E'}`.

### What the simplified defaults do

- Format: five selected fields at the final checkpoint, not 240 annotated
  heatmap cells. Both subsets share one axis; gray target ticks are inventory
  coverage, not an assumed 100% ideal. The same five fields are used for all
  three metrics. They expose format differences and are not a schema average.
- Concentration: four fields and two panels, combining the subsets. Email and
  passport contrast with birth-date/CVV concentration. Both original diagnostics
  remain: most-common whole-value share and distinct/observed values.
- MAC: top-three-template mass at epochs 3/16 and in the target. No 95%+ gray
  remainder or dense pattern legend. **This is a concentration summary, not a
  template-identity comparison**: top-k templates are selected separately for
  each distribution, with the observed-value denominator unchanged.

For the original MAC question about individual shapes, use
`plot_templates_mac_address(data, view="templates", top_k=3, epoch=16)`.
In YAML change `view: templates` and remove `epochs`. You can pass an explicit
`templates` list and concise mappings via `style.labels`; otherwise templates
are selected by pooled listed target share. The function defaults this detail
view to 480 points; in YAML also set `style: {width_pt: 480}` when using raw,
long pattern labels. An entry absent from the truncated top-20
listing remains N/A, never zero. Top-k must be between 1 and 20, and all requested
ranks must be present for the concentration view. Captions and selected-template
identities are exported alongside the figures.

Fast mode verifies the hashes and checkpoint bindings of **selected** inputs;
it does not pretend to rerun the full scientific audit. Cached reads are
invalidated when the source size/mtime/ctime or bundle index changes. Run
`validate --audit-report` after collecting new data and before final publication.

## Reproduce the full report

```bash
uv sync --frozen --extra plots

# Once: collect completed evaluations into the independent input directory.
python -m src.edit_regen.visualization collect

# Render the complete suite, with an independent comparison to report tables.
python -m src.edit_regen.visualization report --audit-report

# Optional: compile every LaTeX table into reviewable PDF books.
python -m src.edit_regen.visualization compile --tex-engine tectonic
```

The current workspace also has Tectonic at `.cache/paper_tools/tectonic`; pass
that path to `--tex-engine` to compile here. Tectonic downloads its TeX packages
on first use. Alternatively, run XeLaTeX twice on each component's `tables.tex`.
The table-book wrapper uses DejaVu Sans/Mono, `fontspec`, `booktabs`, `longtable`,
`caption`, and `hyperref`. Individual main table snippets only need `booktabs`;
appendix snippets also need `longtable`. Figures do not require TeX to render.

Useful options:

```bash
python -m src.edit_regen.visualization validate --audit-report
python -m src.edit_regen.visualization render --components vae --dpi 600
python -m src.edit_regen.visualization render --formats pdf svg png
python -m src.edit_regen.visualization render --data-root /path/to/plot_data --output /path/to/plots_out
python -m src.edit_regen.visualization collect --refresh

# Optional output QA and visual-review contact sheets (requires PyMuPDF).
uv sync --frozen --extra plots-qa
python -m src.edit_regen.visualization check-output --contact-sheets
```

## Input layout and configuration

The default config is `config/visualization/paper.yaml`. Its `data_root` is
`plot_data`, and `output_root` is `plots_out`. These paths are resolved against
the repository, regardless of the invoking directory. CLI path overrides are
resolved against the invoking directory. A custom config can set
`repository_root` explicitly.

```text
plot_data/
  bundle.json                      # destination hashes and original provenance
  vae/{3ep,5ep,ep8,ep11,ep14,ep15,ep16}/{ours,mockaroo}/
    manifest.json
    metrics/*.csv
  dm/heldout_profile_ddim_metrics.json
  regen/conditioning_controls.json
  context/                         # source reports and original plot_utils.py

plots_out/
  README.md                        # start here
  paper/vae/                       # independent compact previews and exports
  {vae,dm,regen}/
    README.md                      # figure gallery, captions and table links
    main/                          # VAE paper figures
    appendix/                      # VAE detailed plots and verbatim examples
    mockups/                       # downstream historical PoC views
    tables/{main,appendix}/*.tex    # input-ready LaTeX, with CSV counterparts
    figures.pdf                    # vector review book at native figure sizes
    figures.tex                    # individual figure insertion snippets
    tables.tex                     # compilable table book
    tables.pdf                     # after compile
    manifest.json                  # output hashes, source/config/code bindings
```

Collection reads only the catalog's explicitly listed evaluations. It copies
the 11 metric CSVs and manifest from each VAE evaluation, plus the two downstream
JSON files and context sources. The final retrieval probes are converted from
their manifest-bound, small Arrow matrices to two CSVs; no large decode shards
or weights are copied. The current bundle is approximately 109 MB, principally
840,000 per-profile diagnostic rows.

Rendering reads **only `plot_data`**. Paths inside the original manifests and
the bundle's `source` entries are provenance, not live dependencies. The whole
directory can be copied to another machine. CSV/JSON inputs and generated plots
are intentionally Git-ignored, like existing evaluation outputs; source code,
the catalog and dependency lock remain versionable.

`collect` rejects a changed existing input unless `--refresh` is supplied, and
commits its bundle index last. `render`/`validate` reject missing or modified
snapshot files. After running a new evaluation or recomputing CPU metrics, run
`collect --refresh` explicitly. This keeps the existing evaluator's run-local
provenance intact without coupling evaluator execution to paper rendering.
To use another evaluation, change its `source`, `checkpoint_prefix`, cumulative
epoch and destination in the catalog, then collect. The VAE figure recipe is
specifically for this lineage, including the epoch-14/15/16 stage comparison;
it is not an automatic experiment discovery or cross-dataset pooling system.

## Full-report figure and table choices

The existing full report includes `diversity_compact` (230 TeX points, one column)
or `identifier_diversity_and_fidelity` (480 points, two columns), depending on
space. The compact view shows three contrasting trajectories; the comprehensive
view includes every identifier and separates shape, support and exact recovery.
`reconstruction_and_latent_use` establishes the reconstruction/conditioning
result. `posterior_concentration` motivates separately learning and evaluating
the latent prior. `format_stage_tradeoffs` supports a focused discussion of the
additional training stage, with the confounding stated in its caption.

The appendix includes all 27 fields' value-token accuracy; all 15 identifiers'
global, region-conditional and relaxed template match, exact recovery, effective
support, template TV and unseen mass; serialization flags; checksums and their
shuffled controls; top-1 concentration and distinct ratios; posterior coordinate
geometry; all four posterior draws; per-profile CDFs and length strata; actual
32-by-32 retrieval matrices; changes across the format stage; and top-template
mass. Tables preserve complete route/field/checkpoint coverage at appropriate
precision. A text supplement retains all final precommitted examples verbatim;
the paper tables use deterministic row-zero excerpts, not selected successes.

Each figure has vector PDF, editable-text SVG and a 300-DPI opaque PNG preview,
a standalone caption, and (except the conceptual diagram) a companion CSV.
CSV inputs retain full precision; tables intentionally format numbers for print.
Figures preserve the supplied 230/480-point widths without tight-bbox resizing.
Colors, marker shapes, the 9/8/7-point hierarchy and 1.25-point strokes are adapted
from `sources/plot_utils.py`; unrelated plotting globals are not imported.

`figures.tex` paths are relative to `plots_out`; select only the desired snippets.
Use `\columnwidth` for the compact figure and `\textwidth` for the two-column
figures. The generated snippet uses each figure's native size to avoid silently
enlarging the one-column figure.

## Scientific interpretation

- This VAE evaluation reconstructs encoded held-out profiles at their source
  lengths. Across-profile diversity is not evidence of unconditional generation,
  prior sample quality, non-memorization, privacy, or a matched comparison against
  LMs/Faker. Supplied baseline screenshots motivate the work but do not establish
  a controlled comparison with this lineage; their numbers are not pooled here.
- `5ep` means **six cumulative epochs**. All stage coordinates come from the
  user-confirmed report mapping; no epoch is inferred from a directory name.
- Format ceilings are measured targets. Zero inventory coverage is unavailable,
  not a zero-scoring model. Character-class templates measure shape, not semantic
  validity. Exact recovery is whole-value equality, separate from token accuracy.
- Effective support is `exp(entropy)`, normalized by the same cohort's target
  when shown as a ratio. One does not establish equality of the distributions.
  Counts, mode share and the full field inventory reveal remaining concentration.
- The posterior concentrates while KL stays high and all dimensions are active.
  This is not classic posterior collapse to the prior. Aggregate variance uses
  the law of total variance and does not establish joint Gaussianity.
- Format loss and extra training are confounded at epochs 15/16. There is no
  matched continuation without format loss. The figures describe stage changes,
  not a causal benefit of that objective.
- Checksum rates divide by checkable values. Wilson bars are descriptive
  binomial intervals with those denominators, not seed variation or paired tests.
  Similar control rates do not prove conditional independence. The IBAN chance
  reference uses the exact `1/97`, not the rounded `0.0103`.
- Posterior draws are four perturbations of the same trained model, not four
  independent runs. The retrieval probe contains only 32 equal-length profiles.
- The old DDIM PoC uses a different, 20-field source VAE and supplied layouts.
  The old ReGen PoC uses a deterministic encoder and rematched stories. Neither
  is an end-to-end evaluation of the current 10M VAE stack. Prospective protocol
  tables explicitly say “Not evaluated”; no synthetic results or fake curves
  are inserted. DDIM collision metrics with `evaluated=0` are not privacy results.

## Verification and extension

`validate` checks hashes, checkpoint bindings, protocol compatibility, unique
row identities, all routes, matched cohorts and source lengths, token-weighted
accuracy/CE, validity counts, posterior variance identities, checksum denominators,
and stable target diagnostics. `--audit-report` independently checks the numeric
tables in sections 3–11 of the supplied report at their displayed precision.
Any discrepancies are written to `lineage_report_audit.json`; the CSV remains
authoritative. Narrative/causal statements are not used as numerical evidence.

```bash
python -m pytest -q tests/test_visualization.py tests/test_paper_visualization.py
```

The module is split into collection/validation (`data.py`), styling (`style.py`),
VAE figures (`vae.py`), LaTeX tables (`tables.py`), downstream PoC views
(`downstream.py`), and exports (`export.py`). Add a figure using `Writer.figure`
and a table using `Writer.table` so captions, source bindings, review books and
indexes stay synchronized. Collection is the integration boundary with
`src/edit_regen/evaluation`; no evaluator or model behavior is changed.
The separate paper workflow uses `paper_data.py` (lazy verified slices),
`paper.py` (individual figures/tables), and `paper_cli.py` (recipe/watch loop).
Add a new topic as one `plot_NAME`/`table_NAME` pair sharing a table-data builder,
then register it in `PLOTS`/`TABLES` and add its recipe and CLI choice. This keeps
the report's comprehensive design independent of paper-specific choices.
