"""Readers for the RMIA comparison CSVs of eval_reference_pii_rmia_privasis.

The input boundary is that script's output. No upstream imports, inference or raw
text are needed, and no prepared loss pickle is read: the reference-ratio attack
the CSVs already contain is the only attack this family reports.

Every visual reports **leakage gain**: a treatment's attack on its own models,
over the attack on the same leftover PII in the unscrubbed baseline's models.
Raw attack scores are the two halves of that ratio, never the plotted quantity.
"""

from __future__ import annotations

import io
import re
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
import yaml

from .data import REPO, DataError
from .paper import LiveFiles

DEFAULT_CONFIG = REPO / "config/visualization/mia.yaml"
METRICS = ("AUC", "TPR@1%FPR", "TPR@5%FPR")
IDENTITY = ["model", "dataset", "pii_type"]
# The unscrubbed strategy (FNR = 100%), whose models saw every PII of every
# other treatment and therefore carry the denominator of the leakage gain.
BASELINE_STRATEGY = "scenario0"
RAW_SUFFIX = "_raw.csv"
# The corpus was rebuilt so every PII type keeps at least 1% of its instances,
# so a scrubber cannot leave less than that behind whatever its measured TPR
# says. Detection rates are floored to that FNR rather than plotted at zero.
MIN_FNR_PCT = 1.0
# privasis_short stores the PrivASIS cleaner under olmo_privasis_privasis_cleaner
# but names its pickles privasis_privasis, so the two producer names are one
# scrubber and share one detection rate.
STRATEGY_ALIASES = {"privasis_cleaner": "privasis", "privasis_cleaner_masked": "privasis_masked"}
# A rewriter's masked twin masks the spans the rewriter detected instead of
# rewriting them, so it is read at the rewriter's own detection rate.
MASKED_SUFFIX = "_masked"
# The producer prefixes a model with the corpus it was trained on, so one
# scrubber appears once per corpus and a measured removal rate belongs to that
# pair, not to the scrubber alone. A prefix that is not listed here stays on the
# name, which shows up as an unjoined N/A rather than as another corpus's rate.
CORPORA = ("privasis", "nemotron")
MODEL_LABEL = re.compile(rf"(?:^|_)({'|'.join(CORPORA)})_(?:rewritten_)?(?:random_)?(.+)$")


def with_detection(frame, rates):
    """``frame`` joined to its detection rates by corpus, strategy and PII type.

    A missing measurement does not erase a known rate, and a masked twin takes
    its rewriter's rate, since it masks the spans the rewriter detected.
    """
    rates = rates.rename(columns={"strategy": "rated"})
    return (
        frame.assign(rated=frame.strategy.str.removesuffix(MASKED_SUFFIX))
        .merge(rates, on=["corpus", "rated", "pii_type"], how="left", validate="many_to_one")
        .drop(columns="rated")
    )


def twin_of(strategies, twins=None):
    """The rewriter each strategy belongs to: a masked twin its rewriter, others themselves.

    ``twins`` names pairs the suffix cannot, as OpenPipe's scrub for its rewrite.
    """
    twins = twins or {}
    return strategies.map(lambda name: twins.get(name, name.removesuffix(MASKED_SUFFIX)))


def mean_over_pii(frame, keys, columns, sds=()):
    """One row per ``keys`` group: the arithmetic mean of ``columns`` over its PII types.

    A group missing any PII type's value is N/A rather than a mean over fewer
    types, so every merged point averages the same types. An SD combines as that
    of a mean of independent cells, sqrt(sum sd^2) / n.
    """
    grouped = frame.groupby(keys, dropna=False, sort=False)
    out = grouped[list(columns)].agg(lambda x: x.mean() if x.notna().all() else np.nan)
    for sd in sds:
        out[sd] = grouped[sd].agg(lambda x: np.sqrt((x**2).sum()) / len(x) if x.notna().all() else np.nan)
    out["pii_types"] = grouped.pii_type.nunique()
    return out.reset_index().assign(pii_type="all")


def fn_csv(csv, baseline=BASELINE_STRATEGY):
    """The false-negative transfer CSV eval_reference_pii_rmia_privasis writes beside an RMIA CSV.

    Its models are always the unscrubbed baseline and its datasets name the
    treatment whose leftover PII was attacked, so it is the denominator of the
    leakage gain. Deriving the name rather than declaring it in the recipe makes
    it impossible to pair a treatment with another run's baseline by accident.
    """
    path = PurePosixPath(str(csv))
    if not path.name.endswith(RAW_SUFFIX):
        raise DataError(f"RMIA CSVs must be named *{RAW_SUFFIX} to locate their baseline transfer CSV: {csv}")
    return str(path.with_name(f"{path.name[: -len(RAW_SUFFIX)]}_{baseline}_fn{RAW_SUFFIX}"))


def leakage_gain(mia, baseline):
    """Attack on the treated models over the same false negatives on the unscrubbed models.

    1.0 means the treatment's residual PII is no more exposed than it would be
    with no scrubbing at all. A baseline that resolves no attack at this
    operating point leaves the ratio undefined, so the draw is dropped rather
    than reported as an infinite gain.
    """
    mia = pd.to_numeric(mia, errors="raise").astype(float)
    baseline = pd.to_numeric(baseline, errors="raise").astype(float)
    return mia / baseline.where(baseline > 0)


def parse_detection_rates(raw):
    """The shipped measurements: one row per corpus, PII type and scrubber.

    One parser for the one file, because the MIA and extraction families read
    the same measurements and a change to its shape must not reach one of them
    only. The 1% FNR floor is a property of the corpus rather than of a
    measurement, so it is applied here and the recorded rates stay untouched.
    """
    document = yaml.safe_load(raw)
    if document.get("version") != 1:
        raise DataError("Expected detection-rate file version 1")
    if unknown := set(document["rates"]) - set(CORPORA):
        raise DataError(f"Detection rates are keyed by corpus first; unknown: {sorted(unknown)}")
    frame = pd.DataFrame(
        [
            {
                "corpus": trained_on,
                "pii_type": pii,
                "strategy": STRATEGY_ALIASES.get(strategy, strategy),
                "detection_pct": 100 * rate,
            }
            for trained_on, types in document["rates"].items()
            for pii, values in types.items()
            for strategy, rate in values.items()
        ]
    )
    if not frame.detection_pct.between(0, 100).all():
        raise DataError("Detection TPR must be in [0, 1]")
    frame["detection_pct"] = frame.detection_pct.clip(upper=100 - MIN_FNR_PCT)
    return frame


def load_config(path=DEFAULT_CONFIG):
    path = Path(path).resolve()
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict) or config.get("version") != 1:
        raise DataError("Expected MIA catalog version 1")
    root = Path(config.get("repository_root", REPO)).resolve()
    for key in ("data_root", "output_root", "detection_rates"):
        config[key] = root / config[key]
    return {**config, "config_path": path, "repository_root": root}


def _split(model):
    match = MODEL_LABEL.search(str(model).strip())
    return (match[1], match[2]) if match else ("", str(model).strip())


def scenario(model):
    """The scrubber a producer's model label names, kept verbatim when unrecognized.

    The corpus prefix and the treatment prefixes (random replacement, rewritten
    documents, and the two together) are stripped so the same scrubber joins its
    detection rate under one name, and the aliases fold a producer's second
    spelling onto the first.
    """
    name = _split(model)[1]
    return STRATEGY_ALIASES.get(name, name)


def corpus(model):
    """The corpus a producer's model label was trained on, empty when unrecognized.

    Detection rates are measured per corpus, so the corpus is half the key that
    joins an attack to the share of PII its treatment removed.
    """
    return _split(model)[0]


def _integers(series, what):
    values = pd.to_numeric(series, errors="raise")
    if not np.isfinite(values).all() or (values < 0).any() or (values % 1 != 0).any():
        raise DataError(f"{what} must be nonnegative integers")
    return values.astype(int)


def normalize_results(frame, *, metric):
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}")
    frame = frame.copy()
    if metric in frame.columns:
        frame["score"] = frame[metric]
    required = {*IDENTITY, "ref_idx", "score"}
    if missing := required - set(frame):
        raise DataError(f"RMIA CSV is missing columns: {sorted(missing)}")
    if frame.empty or frame[list(required)].isna().any().any():
        raise DataError("RMIA CSV must have nonempty, complete score rows")
    if "metric" in frame:
        available = set(frame.metric.dropna())
        if metric not in available:
            raise DataError(f"CSV does not contain metric {metric!r}; available: {sorted(available)}")
        frame = frame[frame.metric == metric].copy()
    else:
        frame["metric"] = metric
    frame["mia"] = pd.to_numeric(frame.pop("score"), errors="raise")
    if not np.isfinite(frame.mia).all():
        raise DataError("RMIA scores must be finite")
    if not frame.mia.between(0, 100).all():
        raise DataError("RMIA scripts store scores in percent, in [0, 100]")
    frame["ref_idx"] = _integers(frame.ref_idx, "Reference IDs")
    if "bootstrap_idx" in frame:
        frame["bootstrap_idx"] = _integers(frame.bootstrap_idx, "Resample IDs")
        frame["bootstrap_alignment"] = "bootstrap_idx"
    else:
        # Older PrivASIS CSVs omit this column. Their writers emit each
        # reference's draws sequentially; ordinal within that group is the key.
        frame["bootstrap_idx"] = frame.groupby([*IDENTITY, "ref_idx"]).cumcount()
        frame["bootstrap_alignment"] = "within-reference row order"
    if frame.duplicated([*IDENTITY, "ref_idx", "bootstrap_idx"]).any():
        raise DataError("Duplicate RMIA reference/resample identities")
    # The treatment is named by the dataset, not the model: the transfer CSV
    # attacks every treatment's leftover PII with the same baseline models.
    frame["strategy"] = frame.dataset.map({value: scenario(value) for value in frame.dataset.unique()})
    frame["corpus"] = frame.dataset.map({value: corpus(value) for value in frame.dataset.unique()})
    return frame


def pool_references(frame, keys=IDENTITY):
    """Average every reference's attack scores within one draw, by identity, never row position.

    An N-reference RMIA attack is one attack, not N: the references are internal
    to the estimator, so both halves of the leakage gain pool as attack scores
    and the ratio is taken afterwards. What remains between draws is the
    uncertainty of resampling the PII, which is what the error bars report.

    Columns constant within a key are carried through. One that varies describes
    a single reference's attack rather than the pooled one, so it does not survive.
    """
    values = [name for name in ("mia", "baseline") if name in frame]
    index = [*keys, "bootstrap_idx"]
    wide = frame.pivot(index=index, columns="ref_idx", values=values)
    if wide["mia"].isna().any().any():
        raise DataError("Reference pooling requires every reference for every draw")
    # A baseline absent for one reference stays absent: the gain is undefined, never partly pooled.
    pooled = pd.DataFrame({name: wide[name].mean(axis=1, skipna=False) for name in values}).reset_index()
    grouped = frame.groupby(keys, sort=False, dropna=False)
    carried = [
        name
        for name in frame.columns
        if name not in {*index, "ref_idx", *values} and grouped[name].nunique(dropna=False).eq(1).all()
    ]
    return pooled.merge(frame.drop_duplicates(keys)[[*keys, *carried]], on=keys, validate="many_to_one")


class MIAData(LiveFiles):
    """Lazy live-file reader for notebooks and the paper watch loop."""

    family = "mia"

    def __init__(self, config=DEFAULT_CONFIG, *, data_root=None):
        self.config = load_config(config) if not isinstance(config, dict) else config
        super().__init__(Path(data_root or self.config["data_root"]).absolute())

    def results(self, csv, *, metric):
        frame = self.read(csv, lambda raw: pd.read_csv(io.BytesIO(raw)), kind="csv")
        return normalize_results(frame, metric=metric)

    def transfer_csv(self, csv, *, metric):
        """The baseline transfer CSV beside an RMIA CSV, named after that run's own unscrubbed arm.

        The producer spells the baseline into the file name, and the spelling
        followed the models: the privasis runs wrote the bare strategy
        (``_scenario0_fn_raw.csv``), the nemotron runs the model name
        (``_nemotron_scenario0_fn_raw.csv``). Both candidates come from the run's
        own baseline rows, so the pairing stays derived rather than declared and
        a treatment still cannot divide by another run's baseline.
        """
        arms = self.results(csv, metric=metric)
        arms = arms[arms.strategy.eq(BASELINE_STRATEGY)]
        candidates = dict.fromkeys([*sorted(set(arms.model) | set(arms.dataset)), BASELINE_STRATEGY])
        for name in candidates:
            if (self.root / fn_csv(csv, name)).exists():
                return fn_csv(csv, name)
        tried = [fn_csv(csv, name) for name in candidates]
        raise DataError(f"No baseline transfer CSV beside {csv}; tried {tried}")

    @staticmethod
    def _one_dataset_per_strategy(frame, csv):
        """The gain joins by strategy, which is only a key when it names one dataset."""
        if frame.groupby("strategy").dataset.nunique().gt(1).any():
            raise DataError(f"{csv} gives one strategy several datasets, so joining by strategy is ambiguous")
        return frame

    def gains(self, csv, *, metric, unscrubbed_csv=None):
        """One RMIA CSV's self-attacks joined to the baseline transfer attack on the same draws.

        Both runs bootstrap the same rows from the same seed, so a draw of the
        treatment's own attack and the same draw of the baseline's attack cover
        the same leftover PII and divide directly. The gain itself is left to the
        caller, which pools reference pairs first.

        ``unscrubbed_csv`` names another run to take the unscrubbed arm from.
        Random replacement has none of its own — replacing every PII is not "no
        scrubbing" — so both its scenario0 point and the denominator of every
        gain come from the run that does. The two runs then resample their own
        false negatives, so a borrowed denominator is a ratio of attacks on
        same-sized leftover sets, not a draw-for-draw pairing.
        """
        own = self.results(csv, metric=metric)
        own = own[own.model.eq(own.dataset)].reset_index(drop=True)
        if own.empty:
            raise DataError(f"{csv} has no self-attack rows (model == dataset)")
        unscrubbed = unscrubbed_csv or csv
        if unscrubbed != csv:
            if own.strategy.eq(BASELINE_STRATEGY).any():
                raise DataError(f"{csv} has its own {BASELINE_STRATEGY} models; do not borrow another run's")
            lent = self.results(unscrubbed, metric=metric)
            lent = lent[lent.model.eq(lent.dataset) & lent.strategy.eq(BASELINE_STRATEGY)]
            if lent.empty:
                raise DataError(f"{unscrubbed} carries no {BASELINE_STRATEGY} self-attack rows to lend")
            own = pd.concat([own, lent], ignore_index=True)
        transfer_csv = self.transfer_csv(unscrubbed, metric=metric)
        transfer = self.results(transfer_csv, metric=metric)
        if not transfer.model.map(scenario).eq(BASELINE_STRATEGY).all():
            raise DataError(f"{transfer_csv} must attack only the {BASELINE_STRATEGY} models")
        # Strategy, not dataset: a borrowed denominator labels the same treatment
        # with the lending run's dataset names.
        keys = ["strategy", "pii_type", "ref_idx", "bootstrap_idx"]
        own = self._one_dataset_per_strategy(own, csv)
        transfer = self._one_dataset_per_strategy(transfer, transfer_csv)
        merged = own.merge(
            transfer[[*keys, "mia"]].rename(columns={"mia": "baseline"}),
            on=keys,
            how="left",
            validate="one_to_one",
        )
        # The baseline is its own denominator; the producer omits that row
        # because it would repeat the self-attack verbatim.
        merged["baseline"] = merged.baseline.where(merged.strategy.ne(BASELINE_STRATEGY), merged.mia)
        return merged

    def detection(self):
        return self.read(self.config["detection_rates"], parse_detection_rates, kind="detection").copy()
