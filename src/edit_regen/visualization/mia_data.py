"""Readers for prepared reference-loss pickles and RMIA comparison CSVs.

The input boundary is the output of prepare_reference_losses.py and the two
eval_reference_pii_rmia scripts. No upstream imports, inference or raw text are
needed. The cached pickle projection keeps numeric losses, membership masks and
stable sample IDs for matched comparisons; source text is never retained.
"""

from __future__ import annotations

import io
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .data import REPO, DataError
from .paper import LiveFiles

DEFAULT_CONFIG = REPO / "config/visualization/mia.yaml"
METRICS = ("AUC", "TPR@1%FPR", "TPR@5%FPR")
IDENTITY = ["model", "dataset", "pii_type"]


def load_config(path=DEFAULT_CONFIG):
    path = Path(path).resolve()
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict) or config.get("version") != 1:
        raise DataError("Expected MIA catalog version 1")
    root = Path(config.get("repository_root", REPO)).resolve()
    for key in ("data_root", "output_root", "detection_rates"):
        config[key] = root / config[key]
    return {**config, "config_path": path, "repository_root": root}


def scenario(model, *, family):
    """Parse producer labels without silently calling new strategies redaction."""
    model = str(model).strip()
    if family == "redaction":
        if re.fullmatch(r"scenario\s*0", model):
            return "scenario0", 0
        match = re.fullmatch(r"_(half|\d+)(?:_(.+))?", model)
        if match is None:
            raise DataError(f"Unrecognized redaction model label: {model!r}")
        level = 50 if match[1] == "half" else int(match[1])
        if not 0 <= level <= 100:
            raise DataError(f"Protection percentage outside [0, 100]: {model}")
        return match[2] or "redacted", level
    if family != "scrubber":
        raise ValueError("family must be redaction or scrubber")
    match = re.search(r"(?:^|_)privasis_(?:random_)?(.+)$", model)
    return (match[1] if match else model), np.nan


def _integers(series, what):
    values = pd.to_numeric(series, errors="raise")
    if not np.isfinite(values).all() or (values < 0).any() or (values % 1 != 0).any():
        raise DataError(f"{what} must be nonnegative integers")
    return values.astype(int)


def normalize_results(frame, *, metric, family):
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
    frame["score"] = pd.to_numeric(frame.score, errors="raise")
    if not np.isfinite(frame.score).all():
        raise DataError("RMIA scores must be finite")
    if not frame.score.between(0, 100).all():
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
    lookup = {value: scenario(value, family=family) for value in frame.model.unique()}
    frame["strategy"] = frame.model.map(lambda value: lookup[value][0])
    frame["protection_pct"] = frame.model.map(lambda value: lookup[value][1])
    return frame


def pool_pairs(frame):
    """Average adjacent reference pairs by identity and draw, never row position."""
    frame = frame.assign(pair_idx=frame.ref_idx // 2, pair_side=frame.ref_idx % 2)
    keys = [*IDENTITY, "metric", "pair_idx", "bootstrap_idx"]
    paired = frame.pivot(index=keys, columns="pair_side", values="score")
    if set(paired.columns) != {0, 1} or paired.isna().any().any():
        raise DataError("Pair pooling requires both adjacent references for every draw")
    metadata = frame.drop_duplicates(IDENTITY)[
        [*IDENTITY, "strategy", "protection_pct", "bootstrap_alignment"]
    ]
    paired["score"] = (paired[0] + paired[1]) / 2
    return paired[["score"]].reset_index().merge(metadata, on=IDENTITY, validate="many_to_one")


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
    identifiers = [None] * len(frame)
    for key in ("user_id", "original_idx"):
        if key in frame or key in frame.index.names:
            values = frame[key] if key in frame else frame.index.get_level_values(key)
            identifiers = [(key, value) if pd.notna(value) else None for value in values]
            break
    if "pii_type" in frame.index.names and "pii_type" not in frame:
        frame = frame.reset_index("pii_type")
    if "pii_type" not in frame:
        frame = frame.assign(pii_type="all_tokens")
    rows = []
    for pii, losses, labels, identifier in zip(
        frame.pii_type, frame[signal_column], frame.in_out, identifiers, strict=True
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
        # Preserve the notebook's order of reductions: its language figure
        # averages tokens; MIA scores sum them first.
        summed = losses.sum(axis=1)
        inside, outside = labels == -1, labels == 1
        rows.append(
            {
                "sample_id": identifier,
                "pii_type": pii,
                "loss": summed,
                "in_out": labels,
                "L_in": summed[inside].mean() if inside.any() else np.nan,
                "L_out": summed[outside].mean() if outside.any() else np.nan,
                "LR_mean": (summed * labels).mean(),
                "LR_sum": (summed * labels).sum(),
                "out_token_mean": losses[outside].mean() if outside.any() else np.nan,
            }
        )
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

    def results(self, csv, *, metric, family):
        frame = self.read(csv, lambda raw: pd.read_csv(io.BytesIO(raw)), kind="csv")
        return normalize_results(frame, metric=metric, family=family)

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

    def prepared(self, files, *, signal_column="pii_losses"):
        """Load an explicit cohort: a pair, a single split, or a combined pickle.

        Stable IDs are kept internally for matched comparisons; builders export
        aggregate statistics only. No filename-based pairing is applied.
        """
        if isinstance(files, (str, Path)):
            files = [files]
        if not isinstance(files, (list, tuple)) or not files:
            raise ValueError("files must be a path or a nonempty list of prepared pickle paths")
        paths = [(self.root / path).resolve() for path in files]
        if len(set(paths)) != len(paths):
            raise DataError("A prepared cohort lists the same input more than once")
        return pd.concat([self._losses(path, signal_column) for path in files], ignore_index=True)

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
        self._globs.add(members_glob)
        members = sorted(p for p in self.root.glob(members_glob) if "_non_members" not in p.name)
        if not members:
            raise DataError(f"No prepared member pickles match {members_glob}")
        if any("_members" not in path.name for path in members):
            raise DataError("members_glob must select member splits; use explicit files for combined pickles")
        selections, available = [], set()
        for member in members:
            strategy, _ = scenario(member.stem.replace("_members", ""), family="scrubber")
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
        types = {pii for _, _, frame in frames for pii in frame.pii_type}
        if pii_types != "all" and (missing := set(pii_types) - types):
            raise DataError(f"Unavailable PII types: {sorted(missing)}")
        key = (
            tuple(sorted(self.used.items())),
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
                sample_size = int(len(group) * sample_fraction)
                if not sample_size:
                    raise DataError(f"No rows remain after subsampling {member}/{pii}")
                for ref in range(int(num_refs)):
                    rng = np.random.RandomState(seed)
                    for draw in range(int(resamples)):
                        indices = rng.permutation(len(group))[:sample_size]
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
                            }
                        )
        if not results:
            raise DataError("No prepared losses match the selected PII types")
        self._trials[key] = pd.DataFrame(results)
        return self._trials[key].copy()

    def extra_watched(self):
        return {path for pattern in self._globs for path in self.root.glob(pattern)}
