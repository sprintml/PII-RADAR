# Visualization: fast paper iterations

CPU-only figures and LaTeX tables from evaluation outputs. Nothing here loads a
checkpoint, tokenizer, training cache, GPU or W&B session.

| Workflow | Command | Reads | Writes |
| --- | --- | --- | --- |
| MIA paper visual | `paper --visual mia_NAME` | live symlinks under `plot_data/mia` | one plot/table under `plots_out/paper/mia` |

```bash
uv sync --frozen --extra plots
python -m src.edit_regen.visualization paper --list-visuals
python -m src.edit_regen.visualization paper --visual mia_rmia_detection_relation --kind both --formats png pdf svg
python -m src.edit_regen.visualization paper --visual mia_redaction --watch
python -m pytest -q tests/test_mia_visualization.py
```

## Module map

| File | Role |
| --- | --- |
| `data.py` | repository root, `DataError`, hashed JSON helpers |
| `style.py` | palette, typography, markers and shared axes helpers ported from `sources/plot_utils.py` (keep in sync) |
| `paper.py` | single-visual framework: `PaperStyle`, `PaperTable`, `PaperPlot`, `LiveFiles` cache, `dot_rows`/`series_legend`, recipes, `render_one`, watch loop |
| `mia_data.py`, `mia.py` | `MIAData` readers for prepared pickles/RMIA CSVs, and the MIA visuals |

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
directory. `--watch` keeps data and imports warm, rerenders on recipe or input
changes every 0.2 s, and keeps the last preview after invalid YAML. Restart
after editing Python code or the catalog.

`PaperStyle` controls native `width_pt` (230 one column, 480 two), `height_in`
(`null` for row-aware automatic height), `font_size`, `marker_size`, `linewidth`,
preview `dpi`, `title`, `legend`, `annotate`, `xlim`, `ylim`, `sharex`, `sharey`,
`colors` and `labels`. Native widths are preserved on export; SVG text stays
editable and PDF fonts are embedded. Anything else is ordinary Matplotlib on the
returned figure and axes.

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

```text
plot_data/
  mia/{privasis,privasis_random,privasis_rewritten,...} -> ../multimodal_memorization/out/...
plots_out/
  paper/mia/                       # independent previews and exports
```

Figures keep the supplied 230/480-TeX-point widths; PDF/SVG are vector, PNGs use
the configured DPI. Use `\columnwidth` for one-column and `\textwidth` for
two-column figures. Table snippets need `booktabs`.
