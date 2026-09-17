"""Readers for prepared reference-loss pickles and RMIA comparison CSVs.

The input boundary is the output of prepare_reference_losses.py and the two
eval_reference_pii_rmia scripts. No upstream imports, inference or raw text are
needed. The cached pickle projection keeps numeric losses, membership masks and
the PII key; source text is never retained.

Every visual reports **leakage gain**: a treatment's attack on its own models,
over the attack on the same leftover PII in the unscrubbed baseline's models.
Raw attack scores are the two halves of that ratio, never the plotted quantity.
"""

from __future__ import annotations

import io
import pickle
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


def fn_csv(csv, baseline=BASELINE_STRATEGY):
    """The false-negative transfer CSV eval_reference_pii_rmia_privasis writes beside an RMIA CSV.

    Its models are always the unscrubbed baseline and its datasets name the
    treatment whose leftover PII was attacked, so it is the denominator of the
    leakage gain. Deriving the name rather than declaring it in the recipe makes
    it impossible to pair a treatment with another run's baseline.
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


def load_config(path=DEFAULT_CONFIG):
    path = Path(path).resolve()
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict) or config.get("version") != 1:
        raise DataError("Expected MIA catalog version 1")
    root = Path(config.get("repository_root", REPO)).resolve()
    for key in ("data_root", "output_root", "detection_rates"):
        config[key] = root / config[key]
    return {**config, "config_path": path, "repository_root": root}


def scenario(model):
    """The scrubber a producer's model label names, kept verbatim when unrecognized.

    Treatment prefixes (random replacement, rewritten documents) are stripped so
    the same scrubber joins its detection rate under one name.
    """
    match = re.search(r"(?:^|_)privasis_(?:random_|rewritten_)?(.+)$", str(model).strip())
    return match[1] if match else str(model).strip()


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
        # Older onion/PrivASIS CSVs omit this column. Their writers emit each
        # reference's draws sequentially; ordinal within that group is the key.
        frame["bootstrap_idx"] = frame.groupby([*IDENTITY, "ref_idx"]).cumcount()
        frame["bootstrap_alignment"] = "within-reference row order"
    if frame.duplicated([*IDENTITY, "ref_idx", "bootstrap_idx"]).any():
        raise DataError("Duplicate RMIA reference/resample identities")
    # The treatment is named by the dataset, not the model: the transfer CSV
    # attacks every treatment's leftover PII with the same baseline models.
    frame["strategy"] = frame.dataset.map({value: scenario(value) for value in frame.dataset.unique()})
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


def attack_metrics(scores, labels):
    """NumPy equivalent of the notebook's final score_attack ROC definition.

    TPR uses linear interpolation at 1%/5% FPR, as the producer does. Equal
    scores enter together, including at zero FPR. All returned values are %.
    """
    scores, labels = np.asarray(scores, float), np.asarray(labels, bool)
    if scores.ndim != 1 or scores.shape != labels.shape or not np.isfinite(scores).all():
        raise DataError("Attack scores and labels must be aligned finite vectors")
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if not positives or not negatives:
        return {metric: np.nan for metric in METRICS}
    order = np.argsort(-scores, kind="stable")
    ordered = scores[order]
    stops = np.r_[np.flatnonzero(np.diff(ordered)), len(scores) - 1]
    tp = np.cumsum(labels[order])[stops]
    fp = (stops + 1) - tp
    tpr, fpr = np.r_[0, tp] / positives, np.r_[0, fp] / negatives
    return {
        "AUC": float(np.trapezoid(tpr, fpr) * 100),
        "TPR@1%FPR": float(np.interp(0.01, fpr, tpr) * 100),
        "TPR@5%FPR": float(np.interp(0.05, fpr, tpr) * 100),
    }


def _project_losses(raw, path, signal_column):
    """Numeric per-sample projection of one prepared pickle; text columns are dropped."""
    try:
        frame = pd.read_pickle(io.BytesIO(raw))
    except (EOFError, pickle.UnpicklingError) as exc:
        raise DataError(f"Incomplete or invalid prepared pickle: {path}") from exc
    if not isinstance(frame, pd.DataFrame) or not {signal_column, "in_out"} <= set(frame):
        raise DataError(f"Expected prepared {signal_column}/in_out arrays: {path}")
    if any(name is not None for name in frame.index.names):
        frame = frame.reset_index()
    if "pii_type" not in frame:
        frame = frame.assign(pii_type="all_tokens")
    if "user_id" not in frame:
        # Whole-text pickles carry no PII key; the split and position identify the sample.
        frame = frame.assign(user_id=[f"{Path(path).stem}-{i}" for i in range(len(frame))])
    rows = []
    for user, pii, losses, labels in zip(
        frame.user_id, frame.pii_type, frame[signal_column], frame.in_out, strict=True
    ):
        losses, labels = np.asarray(losses), np.asarray(labels)
        if (
            losses.ndim != 2
            or labels.ndim != 1
            or losses.shape[0] != len(labels)
            or not len(labels)
            or not losses.shape[1]
            or losses.dtype.kind not in "fiu"
            or not np.isfinite(losses).all()
            or not np.isin(labels, [-1, 1]).all()
        ):
            raise DataError(f"Malformed reference losses/membership arrays: {path}")
        # MIA scores sum a sample's token losses before ranking.
        rows.append({"user_id": user, "pii_type": pii, "loss": losses.sum(axis=1), "in_out": labels})
    if not rows:
        raise DataError(f"Prepared pickle contains no samples: {path}")
    return pd.DataFrame(rows)


class MIAData(LiveFiles):
    """Lazy live-file reader for notebooks and the paper watch loop."""

    family = "mia"

    def __init__(self, config=DEFAULT_CONFIG, *, data_root=None):
        self.config = load_config(config) if not isinstance(config, dict) else config
        super().__init__(Path(data_root or self.config["data_root"]).absolute())
        self._trials = {}
        self._globs = set()

    def results(self, csv, *, metric):
        frame = self.read(csv, lambda raw: pd.read_csv(io.BytesIO(raw)), kind="csv")
        return normalize_results(frame, metric=metric)

    def gains(self, csv, *, metric):
        """One RMIA CSV's self-attacks joined to the baseline transfer attack on the same draws.

        Both runs bootstrap the same rows from the same seed, so a draw of the
        treatment's own attack and the same draw of the baseline's attack cover
        the same leftover PII and divide directly. The gain itself is left to the
        caller, which pools reference pairs first.
        """
        own = self.results(csv, metric=metric)
        own = own[own.model.eq(own.dataset)].reset_index(drop=True)
        if own.empty:
            raise DataError(f"{csv} has no self-attack rows (model == dataset)")
        transfer = self.results(fn_csv(csv), metric=metric)
        if not transfer.model.map(scenario).eq(BASELINE_STRATEGY).all():
            raise DataError(f"{fn_csv(csv)} must attack only the {BASELINE_STRATEGY} models")
        keys = ["dataset", "pii_type", "ref_idx", "bootstrap_idx"]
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
        def parse(raw):
            document = yaml.safe_load(raw)
            if document.get("version") != 1:
                raise DataError("Expected detection-rate file version 1")
            frame = pd.DataFrame(
                [
                    {"pii_type": pii, "strategy": strategy, "detection_pct": 100 * rate}
                    for pii, values in document["rates"].items()
                    for strategy, rate in values.items()
                ]
            )
            if not frame.detection_pct.between(0, 100).all():
                raise DataError("Detection TPR must be in [0, 1]")
            return frame

        return self.read(self.config["detection_rates"], parse, kind="detection").copy()

    def _losses(self, path, signal_column):
        return self.read(
            path, lambda raw: _project_losses(raw, path, signal_column), kind=f"pickle:{signal_column}"
        ).copy()

    @staticmethod
    def _baseline_arrays(baseline, group, pii, num_refs, member, strategy):
        """The unscrubbed losses for one group's PII keys, aligned to its row order."""
        if baseline is None:
            return None, None
        keys = [(pii, user) for user in group.user_id]
        if missing := [key for key in keys if key not in baseline.index]:
            raise DataError(
                f"The unscrubbed baseline is missing {len(missing)} of {strategy}'s {pii} keys "
                f"({member}); it must cover every treatment's false negatives"
            )
        aligned = baseline.loc[keys]
        if any(len(value) < num_refs for value in aligned.loss):
            raise DataError(f"The unscrubbed baseline has fewer than {num_refs} reference models")
        return (
            np.stack([value[:num_refs] for value in aligned.loss]),
            np.stack([value[:num_refs] == -1 for value in aligned.in_out]),
        )

    def loss_trials(
        self,
        *,
        members_glob,
        signal_column="pii_losses",
        num_refs=4,
        resamples=100,
        sample_fraction=0.95,
        seed=42,
        pii_types="all",
        strategies="all",
        exclude=None,
    ):
        """Seeded subsampled loss attacks per reference, as in scrub.ipynb; cached per input set."""
        if int(num_refs) != num_refs or num_refs <= 0 or int(resamples) != resamples or resamples <= 0:
            raise ValueError("num_refs and resamples must be positive integers")
        if not 0 < sample_fraction <= 1:
            raise ValueError("sample_fraction must be in (0, 1]")
        exclude = exclude or {}
        for name, values in (("pii_types", pii_types), ("strategies", strategies)):
            if values != "all" and (
                not isinstance(values, (list, tuple)) or not values or len(set(values)) != len(values)
            ):
                raise ValueError(f"{name} must be 'all' or a nonempty unique list")
        patterns = [members_glob] if isinstance(members_glob, str) else list(members_glob or [])
        if not patterns or len(set(patterns)) != len(patterns):
            raise ValueError("members_glob must be one glob or a unique nonempty list of globs")
        if any(not isinstance(pattern, str) or not pattern for pattern in patterns):
            raise ValueError("Glob patterns must be nonempty strings")
        self._globs.update(patterns)
        # Several globs pool producers that live under different roots.
        members = sorted(
            {p for pattern in patterns for p in self.root.glob(pattern) if "_non_members" not in p.name}
        )
        if not members:
            raise DataError(f"No prepared member pickles match {members_glob}")
        if any("_members" not in path.name for path in members):
            raise DataError("members_glob must select member splits; use explicit files for combined pickles")
        selections, available = [], set()
        for member in members:
            strategy = scenario(member.stem.replace("_members", ""))
            available.add(strategy)
            if strategies == "all" or strategy in strategies:
                nonmember = member.with_name(member.name.replace("_members", "_non_members", 1))
                selections.append((member, nonmember, strategy))
        if strategies != "all" and (missing := set(strategies) - available):
            raise DataError(f"Unavailable strategies: {sorted(missing)}")
        if not selections:
            raise DataError("No prepared pickles match the requested strategies")
        # Hash/read selected inputs before consulting the derived cache so live
        # replacements invalidate it and every plot retains input provenance.
        frames = [
            (
                m,
                strategy,
                pd.concat(
                    [self._losses(m, signal_column), self._losses(n, signal_column)], ignore_index=True
                ),
            )
            for m, n, strategy in selections
        ]
        # The unscrubbed models are the denominator of every leakage gain, so they
        # are read whatever ``strategies`` selects for display.
        baselines = [m for m in members if scenario(m.stem.replace("_members", "")) == BASELINE_STRATEGY]
        if len(baselines) > 1:
            raise DataError(f"Several {BASELINE_STRATEGY} baselines match {members_glob}: {baselines}")
        baseline = None
        if baselines:
            path = baselines[0]
            baseline = pd.concat(
                [
                    self._losses(path, signal_column),
                    self._losses(path.with_name(path.name.replace("_members", "_non_members", 1)), signal_column),
                ],
                ignore_index=True,
            ).set_index(["pii_type", "user_id"])
            if baseline.index.has_duplicates:
                raise DataError(f"Baseline {path} repeats a (pii_type, user_id) key")
        types = {pii for _, _, frame in frames for pii in frame.pii_type}
        if pii_types != "all" and (missing := set(pii_types) - types):
            raise DataError(f"Unavailable PII types: {sorted(missing)}")
        # ``used`` accumulates over the session, so the selection itself is part
        # of the key: a narrower glob must not reuse a wider call's trials.
        key = (
            tuple(sorted(self.used.items())),
            tuple(sorted(str(member) for member in members)),
            signal_column,
            num_refs,
            resamples,
            sample_fraction,
            seed,
            "all" if pii_types == "all" else tuple(pii_types),
            tuple(sorted((strategy, tuple(types)) for strategy, types in exclude.items())),
        )
        if key in self._trials:
            return self._trials[key].copy()
        results = []
        for member, strategy, frame in frames:
            for pii, group in frame.groupby("pii_type", sort=False):
                if (pii_types != "all" and pii not in pii_types) or pii in exclude.get(strategy, []):
                    continue
                if any(len(value) < num_refs for value in group.loss):
                    raise DataError(f"{member} has fewer than {num_refs} reference models")
                losses = np.stack([value[:num_refs] for value in group.loss])
                labels = np.stack([value[:num_refs] == -1 for value in group.in_out])
                # The baseline restricted to this strategy's surviving PII, in the
                # strategy's own row order, so one permutation draws the same keys
                # from both and the two attacks divide draw for draw.
                base_losses, base_labels = self._baseline_arrays(
                    baseline, group, pii, num_refs, member, strategy
                )
                sample_size = int(len(group) * sample_fraction)
                if not sample_size:
                    raise DataError(f"No rows remain after subsampling {member}/{pii}")
                for ref in range(int(num_refs)):
                    rng = np.random.RandomState(seed)
                    for draw in range(int(resamples)):
                        indices = rng.permutation(len(group))[:sample_size]
                        transfer = (
                            {f"{name}_baseline": np.nan for name in METRICS}
                            if base_losses is None
                            else {
                                f"{name}_baseline": value
                                for name, value in attack_metrics(
                                    -base_losses[indices, ref], base_labels[indices, ref]
                                ).items()
                            }
                        )
                        results.append(
                            {
                                "model": member.parent.name,
                                "dataset": member.stem.replace("_members", ""),
                                "strategy": strategy,
                                "pii_type": pii,
                                "ref_idx": ref,
                                "bootstrap_idx": draw,
                                "samples": len(group),
                                "member_samples": int(labels[:, ref].sum()),
                                **attack_metrics(-losses[indices, ref], labels[indices, ref]),
                                **transfer,
                            }
                        )
        if not results:
            raise DataError("No prepared losses match the selected PII types")
        self._trials[key] = pd.DataFrame(results)
        return self._trials[key].copy()

    def extra_watched(self):
        return {path for pattern in self._globs for path in self.root.glob(pattern)}
