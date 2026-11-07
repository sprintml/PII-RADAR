"""MIA visuals: PII detection rate against leakage gain, from the RMIA and InforMIA comparison CSVs.

The input boundary is the output of ``eval_reference_pii_rmia_privasis``: one
CSV of every treatment's attack on its own models and, beside it, the
``*_scenario0_fn_raw.csv`` transfer CSV of the unscrubbed models attacked on
every treatment's leftover PII. Nothing is re-inferred. **Leakage gain** is the
attack on a treatment's own models over the attack on the same leftover PII in
the unscrubbed models: a treatment that removes most PII leaves a small,
distinctive residue, and the gain is how much more exposed that residue is than
with no scrubbing at all. ``kind: attack`` draws one half of that ratio itself
against the detection rate: the unscrubbed models' attack on each scrubber's
leftover PII, or the scrubbed models' attack on their own. The InforMIA family
reads the same layout from its own catalog.
"""

from __future__ import annotations

import io
import re
from pathlib import PurePosixPath

import numpy as np
import pandas as pd

from .paper import DataError, LiveFiles, PaperPlot, PaperStyle, figure, rc
from .relation import (
    BASELINE_STRATEGY,
    EXPOSURE_DRAWING,
    CORPORA,
    HALVES,
    REFERENCE,
    STRATEGY_ALIASES,
    TREATMENT,
    agreement,
    attack_scores,
    bar_rows,
    bars,
    draw,
    exposure,
    exposures,
    parse_detection_rates,
    select,
    with_detection,
)
from .style import PII_ORDER, paper_style

METRICS = ("AUC", "TPR@1%FPR", "TPR@5%FPR")
IDENTITY = ["model", "dataset", "pii_type"]
RAW_SUFFIX = "_raw.csv"
# The producer prefixes a model with the corpus it trained on and its treatment
# (rewritten documents, random replacement, both); what is left names the scrubber.
# The longest corpus is tried first, so nemotron_gpt is not read as nemotron's gpt_ scrubber.
MODEL_LABEL = re.compile(
    rf"(?:^|_)({'|'.join(sorted(CORPORA, key=len, reverse=True))})_(?:rewritten_)?(?:random_)?(.+)$"
)


def _split(model):
    match = MODEL_LABEL.search(str(model).strip())
    return (match[1], match[2]) if match else ("", str(model).strip())


def scenario(model):
    """The scrubber a model label names, under the rate file's spelling; verbatim when unrecognized."""
    name = _split(model)[1]
    return STRATEGY_ALIASES.get(name, name)


def corpus(model):
    """The corpus a model label was trained on, empty when unrecognized."""
    return _split(model)[0]


def normalize_results(frame, *, metric):
    """One CSV's rows at ``metric``: a percentage score per model, dataset, PII type, reference and draw."""
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}")
    columns = [*IDENTITY, "ref_idx", "bootstrap_idx", metric]
    if missing := set(columns) - set(frame):
        raise DataError(f"CSV is missing columns: {sorted(missing)}")
    frame = frame[columns].rename(columns={metric: "mia"})
    if frame.empty or frame.isna().any().any():
        raise DataError("CSV must have nonempty, complete score rows")
    frame = frame.astype({"mia": float})
    if not np.isfinite(frame.mia).all() or not frame.mia.between(0, 100).all():
        raise DataError("Scores are percentages in [0, 100]")
    for column in ("ref_idx", "bootstrap_idx"):
        values = pd.to_numeric(frame[column], errors="raise")
        if (values < 0).any() or (values % 1 != 0).any():
            raise DataError(f"{column} must be nonnegative integers")
        frame[column] = values.astype(int)
    if frame.duplicated([*IDENTITY, "ref_idx", "bootstrap_idx"]).any():
        raise DataError("Duplicate reference/resample identities")
    # The treatment is named by the dataset, not the model: the transfer CSV
    # attacks every treatment's leftover PII with the same baseline models.
    names = {value: (corpus(value), scenario(value)) for value in frame.dataset.unique()}
    frame["corpus"] = frame.dataset.map(lambda value: names[value][0])
    frame["strategy"] = frame.dataset.map(lambda value: names[value][1])
    return frame


def pool_references(frame):
    """Average the references' scores within each draw: an N-reference attack is one attack, not N.

    Both halves pool as attack scores and the ratio is taken afterwards, so what
    remains between draws is the uncertainty of resampling the PII, which is
    what the error bars report. A draw missing a reference on either half stays
    N/A rather than partly pooled.
    """
    keys = [*IDENTITY, "corpus", "strategy", "bootstrap_idx"]
    references = frame.ref_idx.nunique()
    grouped = frame.groupby(keys, sort=False)
    if grouped.ref_idx.nunique().ne(references).any():
        raise DataError("Reference pooling requires every reference for every draw")
    return (grouped[["mia", "baseline"]].sum(min_count=references) / references).reset_index()


def fn_csv(csv, baseline):
    """The transfer CSV the producer writes beside a comparison CSV, spelled with its baseline's name."""
    path = PurePosixPath(str(csv))
    if not path.name.endswith(RAW_SUFFIX):
        raise DataError(f"Comparison CSVs are named *{RAW_SUFFIX}: {csv}")
    return str(path.with_name(f"{path.name[: -len(RAW_SUFFIX)]}_{baseline}_fn{RAW_SUFFIX}"))


class MIAData(LiveFiles):
    """Lazy live-file reader of one attack's comparison CSVs and the detection-rate file."""

    def results(self, csv, *, metric):
        return normalize_results(self.read(csv, lambda raw: pd.read_csv(io.BytesIO(raw))), metric=metric)

    def transfer_csv(self, csv, *, metric):
        """The transfer CSV beside ``csv``, named after that run's own unscrubbed arm.

        The spelling followed the models: the privasis runs wrote the bare
        strategy (``_scenario0_fn_raw.csv``), the nemotron runs the model name
        (``_nemotron_scenario0_fn_raw.csv``). Both candidates come from the
        run's own baseline rows, so a treatment cannot divide by another run's.
        """
        arms = self.results(csv, metric=metric)
        arms = arms[arms.strategy.eq(BASELINE_STRATEGY)]
        candidates = dict.fromkeys([*sorted(set(arms.model) | set(arms.dataset)), BASELINE_STRATEGY])
        for name in candidates:
            if (self.root / fn_csv(csv, name)).exists():
                return fn_csv(csv, name)
        raise DataError(f"No baseline transfer CSV beside {csv}; tried {[fn_csv(csv, name) for name in candidates]}")

    def gains(self, csv, *, metric):
        """Self-attacks of one CSV joined, draw for draw, to the baseline's transfer attack on the same PII."""
        own = self.results(csv, metric=metric)
        own = own[own.model.eq(own.dataset)]
        if own.empty:
            raise DataError(f"{csv} has no self-attack rows (model == dataset)")
        transfer_csv = self.transfer_csv(csv, metric=metric)
        transfer = self.results(transfer_csv, metric=metric)
        if not transfer.model.map(scenario).eq(BASELINE_STRATEGY).all():
            raise DataError(f"{transfer_csv} must attack only the {BASELINE_STRATEGY} models")
        for name, frame in ((csv, own), (transfer_csv, transfer)):
            if frame.groupby("strategy").dataset.nunique().gt(1).any():
                raise DataError(f"{name} gives one strategy several datasets, so joining by strategy is ambiguous")
        keys = ["strategy", "pii_type", "ref_idx", "bootstrap_idx"]
        merged = own.merge(
            transfer[[*keys, "mia"]].rename(columns={"mia": "baseline"}),
            on=keys,
            how="left",
            validate="one_to_one",
        )
        # The baseline is its own denominator; the producer omits that row.
        merged["baseline"] = merged.baseline.where(merged.strategy.ne(BASELINE_STRATEGY), merged.mia)
        return merged

    def detection(self):
        return self.read(self.config["detection_rates"], parse_detection_rates)


def _cohort(data, csv, *, metric, strategies, pii_types):
    """Per-draw pooled attacks of one CSV's selected strategies and PII types."""
    frame = pool_references(data.gains(csv, metric=metric))
    if frame.corpus.nunique() != 1:
        raise DataError(
            f"{csv} mixes corpora {sorted(frame.corpus.unique())}; a gain divides by an arm of its own corpus"
        )
    return select(select(frame, "pii_type", list(pii_types)), "strategy", strategies)


def _gains(frame, keys, metric):
    """The mean and SD over draws of each draw's ratio, grouped by ``keys``."""
    # A baseline that resolves no attack at this operating point leaves the ratio undefined, never infinite.
    frame = frame.assign(gain=frame.mia / frame.baseline.where(frame.baseline > 0))
    return (
        frame.groupby(keys, sort=False)
        .agg(
            gain=("gain", "mean"),
            gain_sd=("gain", "std"),
            mia_pct=("mia", "mean"),
            baseline_pct=("baseline", "mean"),
            draws=("gain", "count"),
        )
        .reset_index()
        .assign(metric=metric)
    )


def _layers(csv, strategies, reference_csv, reference_strategies):
    if reference_strategies and not reference_csv:
        raise ValueError("reference_strategies selects from reference_csv, and none is named")
    layers = [(TREATMENT, csv, strategies)]
    if reference_csv:
        layers.append((REFERENCE, reference_csv, reference_strategies or strategies))
    return layers


def points(
    data,
    *,
    csv,
    strategies,
    reference_csv=None,
    reference_strategies=None,
    metric="TPR@5%FPR",
    pii_types=PII_ORDER,
    exclude=None,
):
    """One row per layer, strategy and PII type: the gain over draws, its SD, both halves, the detection rate.

    ``reference_csv`` adds the reference layer, selecting ``reference_strategies``
    or, without them, the same strategies from that run. ``exclude`` maps a
    strategy to the PII types whose points are left out, in every layer.
    """
    exclude = exclude or {}
    named = {*strategies, *(reference_strategies or ())}
    if unknown := [f"{s}: {pii}" for s, types in exclude.items() for pii in types
                   if s not in named or pii not in pii_types]:  # fmt: skip
        raise ValueError(f"exclude names no drawn point: {unknown}")
    frame = pd.concat(
        [
            _gains(
                _cohort(data, csv, metric=metric, strategies=chosen, pii_types=pii_types),
                ["corpus", "strategy", "pii_type"],
                metric,
            ).assign(layer=layer)
            for layer, csv, chosen in _layers(csv, strategies, reference_csv, reference_strategies)
        ],
        ignore_index=True,
    )
    left_out = [pii in exclude.get(s, ()) for s, pii in zip(frame.strategy, frame.pii_type)]
    return with_detection(frame[~np.array(left_out, dtype=bool)], data.detection())


def totals(
    data,
    *,
    csv,
    strategies,
    reference_csv=None,
    reference_strategies=None,
    metric="TPR@5%FPR",
    pii_types=PII_ORDER,
):
    """One row per layer and strategy: the gain of the attack averaged over every PII type.

    Within a draw both halves average over the PII types first and divide
    afterwards, so a type counts by its score, not by its ratio. A strategy
    must carry every selected type: an average over fewer is another quantity.
    """
    parts = []
    for layer, path, chosen in _layers(csv, strategies, reference_csv, reference_strategies):
        frame = _cohort(data, path, metric=metric, strategies=chosen, pii_types=pii_types)
        if (missing := frame.groupby("strategy").pii_type.nunique().ne(len(pii_types))).any():
            raise DataError(f"{path}: {sorted(missing[missing].index)} lack a selected PII type")
        pooled = frame.groupby(["corpus", "strategy", "bootstrap_idx"], sort=False)[["mia", "baseline"]].mean()
        gains = _gains(pooled.reset_index(), ["corpus", "strategy"], metric).assign(layer=layer)
        # In the order named: the layers pair by position.
        parts.append(gains if chosen == "all" else gains.set_index("strategy").loc[chosen].reset_index())
    return pd.concat(parts, ignore_index=True)


# The column of the pooled frame that holds each half.
HALF_COLUMNS = dict(zip(HALVES, ("baseline", "mia")))


def attacks(data, *, csv, strategies, half, metric="TPR@5%FPR", pii_types=PII_ORDER):
    """One row per strategy and PII type: one half's pooled attack, its mean and SD over draws, and the rate.

    The unscrubbed arm is always a row, at no detection: its models attacked on
    all of their PII, the level both halves are read against.
    """
    if half not in HALVES:
        raise ValueError(f"half must be one of {sorted(HALVES)}")
    chosen = list(dict.fromkeys([*strategies, BASELINE_STRATEGY]))
    frame = _cohort(data, csv, metric=metric, strategies=chosen, pii_types=pii_types)
    scores = (
        frame.groupby(["corpus", "strategy", "pii_type"], sort=False)[HALF_COLUMNS[half]]
        .agg(score="mean", score_sd="std")
        .reset_index()
        .assign(metric=metric, layer=TREATMENT)
    )
    # In the order named: a scrubber's shape is its place in the list.
    scores = scores.sort_values("strategy", key=lambda s: s.map(chosen.index), kind="stable", ignore_index=True)
    return with_detection(scores, data.detection())


def method_gains(data, *, csv, strategies, metric="TPR@5%FPR", pii_types=PII_ORDER):
    """One row per method: its detection rate averaged over the PII types, as ``exposures`` gives it, and its
    gain of ``totals``. The unscrubbed arm keeps its row at no detection and gain 1, the level drawn as a line.
    """
    chosen = dict(csv=csv, strategies=strategies, metric=metric, pii_types=pii_types)
    gains = totals(data, **chosen)[["strategy", "gain", "gain_sd", "draws"]]
    frame = exposures(attacks(data, half="scrubbed", **chosen)).merge(gains, on="strategy", how="left")
    frame.loc[frame.strategy.eq(BASELINE_STRATEGY), "gain"] = 1.0
    return frame


# The kinds drawn one point per method by ``relation.exposure``, and the column each puts on y.
PER_METHOD = {"exposure": "exposure_pct", "method_gain": "gain"}


def plot(data, *, style=None, ax=None, error_scale=1.96, kind="relation", **options):
    """Detection rate against leakage gain, with ``kind: bars`` the gain of ``totals`` as bars,
    with ``kind: attack`` one half of the gain itself, or one point per method (``relation.exposure``):
    with ``kind: exposure`` the share of all PII its scrubbed models' attack reaches, with
    ``kind: method_gain`` its gain of ``totals``. ``kind: agreement`` draws the gain of
    ``csv``'s target model against ``reference_csv``'s, one point per strategy and PII type.

    Bars pair ``strategies`` with ``reference_strategies`` by position. Error
    bars are ``error_scale`` SDs over draws, not confidence intervals.
    """
    if not np.isfinite(error_scale) or error_scale < 0:
        raise ValueError("error_scale must be finite and nonnegative")
    builders = {
        "relation": (points, draw), "bars": (totals, bars), "attack": (attacks, attack_scores),
        "exposure": (lambda data, **chosen: exposures(attacks(data, half="scrubbed", **chosen)), exposure),
        "method_gain": (method_gains, exposure), "agreement": (points, agreement),
    }  # fmt: skip
    if kind not in builders:
        raise ValueError(f"kind must be one of {sorted(builders)}")
    build, drawer = builders[kind]
    # What a per-method panel highlights and names is drawing, not data.
    drawing = {key: options.pop(key) for key in EXPOSURE_DRAWING if key in options} if kind in PER_METHOD else {}
    frame = build(data, **options)
    style = style or PaperStyle(legend="inside")
    if kind == "attack":
        ylabel = f"MIA on {options['half'].title()} (%)"
    elif kind == "exposure":
        ylabel = "PII Exposed to MIA (%)"
    else:
        ylabel = "MIA Leakage Gain"
    with paper_style(style.dpi), rc(style):
        if ax is None:
            _, (ax,) = figure(style)
        extra = {**drawing, "value": PER_METHOD[kind]} if kind in PER_METHOD else {"error_scale": error_scale}
        entries = drawer(ax, frame, style, ylabel=ylabel, **extra)
    table = [(ax.get_ylabel(), bar_rows(frame, style, error_scale=error_scale))] if kind == "bars" else []
    return PaperPlot(ax.figure, [ax], frame, entries, style, table)
