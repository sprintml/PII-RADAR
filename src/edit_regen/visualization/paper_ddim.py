"""DDIM paper visuals: held-out generation audits and training histories of live runs.

The catalog (ddim.yaml) names each run's history, summary and evaluation once and
recipes select runs. Series are runs, reference marks are the held-out cohort, and a
value the artifact does not define is N/A, never zero. Nothing is recomputed from
samples: every number is read from the evaluator's JSON or the trainer's JSONL.
"""

from __future__ import annotations

import copy
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .data import REPO, DataError
from .paper import LiveFiles, PaperPlot, PaperStyle, PaperTable, dot_rows, grid, rc, series_legend
from .style import COLORS, MARKERS, SHADING_ALPHA, heatmap, paper_style, pretty

DEFAULT_CONFIG = REPO / "config/visualization/ddim.yaml"
INPUTS = ("history", "summary", "evaluation")
EVALUATOR = "vae_profile_ddim"
MONITOR_PREFIX = "ddim_monitor/format/"
MONITOR_CHECKS = ("template_rate", "relaxed_template_rate", "region_template_rate", "semantic_rate")
MONITOR_LABELS = {
    "template_rate": "Template",
    "relaxed_template_rate": "Relaxed",
    "region_template_rate": "Region",
    "semantic_rate": "Semantic",
    "all": "All fields",
}
CURVE_METRICS = ("ddim/diffusion_loss", "ddim/snr_low_loss", "ddim/snr_mid_loss", "ddim/snr_high_loss")
CONDITIONING = (
    "Sampling was conditioned on each held-out row's field layout and length, so decoded structure is "
    "compared with that row's cohort and the comparison favors the sampler; these are not unconditional samples."
)


def load_config(path=DEFAULT_CONFIG):
    path = Path(path).resolve()
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict) or config.get("version") != 1:
        raise DataError("Expected DDIM catalog version 1")
    root = Path(config.get("repository_root", REPO)).resolve()
    for key in ("data_root", "output_root"):
        config[key] = root / config[key]
    runs = config.get("runs")
    if not isinstance(runs, dict) or not runs:
        raise DataError("DDIM catalog needs a nonempty runs mapping")
    for name, run in runs.items():
        if not isinstance(run, dict) or not {"history", "evaluation"} & set(run):
            raise DataError(f"Run {name!r} needs a history and/or an evaluation path")
        if unknown := set(run) - {"label", *INPUTS}:
            raise DataError(f"Run {name!r} has unknown keys {sorted(unknown)}")
        run.setdefault("label", name)
    if len({run["label"] for run in runs.values()}) != len(runs):
        raise DataError("Run labels must be unique")
    return {**config, "config_path": path, "repository_root": root}


def _parse_history(raw, path):
    """Long numeric frame of one trainer history; a resumed run's later rows win."""
    records = []
    for number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError as exc:
            raise DataError(f"Invalid history line {number}: {path}") from exc
        step = record.get("step") if isinstance(record, dict) else None
        if not isinstance(step, int) or isinstance(step, bool):
            raise DataError(f"History line {number} lacks an integer step: {path}")
        epoch = _number(record.get("epoch"))
        for metric, value in record.items():
            if metric in ("step", "epoch") or isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            if np.isfinite(value):
                records.append((number, step, epoch, metric, float(value)))
    if not records:
        raise DataError(f"History has no numeric values: {path}")
    frame = pd.DataFrame(records, columns=["order", "step", "epoch", "metric", "value"])
    # The trainer appends to one file, so a resumed or restarted run rewrites
    # overlapping steps; the latest-written value is the one that trained on.
    kept = frame.drop_duplicates(["step", "metric"], keep="last")
    kept = kept.sort_values(["metric", "step"], kind="stable").reset_index(drop=True)
    return kept, len(frame) - len(kept)


class DDIMData(LiveFiles):
    """Live reader of DDIM run histories, summaries and held-out evaluations."""

    family = "ddim"

    def __init__(self, config=DEFAULT_CONFIG, *, data_root=None):
        self.config = load_config(config) if not isinstance(config, dict) else config
        super().__init__(Path(data_root or self.config["data_root"]).absolute())

    @property
    def runs(self):
        return list(self.config["runs"])

    @property
    def labels(self):
        return {run: spec["label"] for run, spec in self.config["runs"].items()}

    def path(self, run, kind):
        """Configured path of one input, or None when the catalog does not list it."""
        if run not in self.config["runs"]:
            raise DataError(f"Unknown run {run!r}; choose from {self.runs}")
        relative = self.config["runs"][run].get(kind)
        return None if relative is None else self.root / relative

    def has(self, run, kind):
        path = self.path(run, kind)
        return path is not None and path.is_file()

    def runs_with(self, kind):
        return [run for run in self.runs if self.has(run, kind)]

    def extra_watched(self):
        # A configured input that does not exist yet must still wake the watcher once written.
        return {self.root / spec[kind] for spec in self.config["runs"].values() for kind in INPUTS if kind in spec}

    def _json(self, run, kind):
        if not self.has(run, kind):
            raise DataError(f"Run {run!r} has no {kind}")
        return self.read(self.path(run, kind), json.loads, kind="json")

    def summary(self, run):
        return copy.deepcopy(self._json(run, "summary"))

    def evaluation(self, run):
        """The evaluator's JSON, checked for identity and denominators; a copy."""
        document = self._json(run, "evaluation")
        if not isinstance(document, dict) or document.get("evaluator") != EVALUATOR:
            raise DataError(f"{run}: not a {EVALUATOR} evaluation")
        generation = document.get("generation", {})
        if "version" not in generation:
            raise DataError(f"{run}: evaluation lacks a generation metrics version")
        profiles = generation.get("profiles")
        if profiles != _get(document, "protocol.samples") or profiles != _get(
            document, "conditioning_adherence.profiles"
        ):
            raise DataError(f"{run}: inconsistent profile denominators")
        if self.has(run, "summary"):
            summary = self._json(run, "summary")
            if summary.get("final_checkpoint_sha256") != document.get("checkpoint_sha256"):
                raise DataError(f"{run}: evaluation is not bound to the run's final checkpoint")
        return copy.deepcopy(document)

    def history(self, run):
        """(long frame of numeric values, superseded row count) for one run."""
        if not self.has(run, "history"):
            raise DataError(f"Run {run!r} has no history")
        path = self.path(run, "history")
        frame, superseded = self.read(path, lambda raw: _parse_history(raw, path), kind="jsonl")
        return frame.copy(), superseded


@lru_cache(maxsize=1)
def _default_data():
    return DDIMData()


# --- shared helpers -------------------------------------------------------------------


def _get(document, path):
    """Nested lookup by dotted path; a missing key is NaN, never zero."""
    value = document
    for key in path.split("."):
        if not isinstance(value, dict) or key not in value:
            return np.nan
        value = value[key]
    return value


def _number(value):
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else np.nan


def _shown(value, unit):
    """Rates are shown in percent; scalars stay in the evaluator's units."""
    number = _number(value)
    return number * 100 if unit == "rate" else number


def _start(data, runs, *, needs):
    data = data or _default_data()
    data.begin()
    available = data.runs_with(needs)
    if runs is None or runs == "all":
        if not available:
            raise DataError(f"No catalogued run has a {needs}")
        return data, available
    runs = list(runs)
    if not runs or len(runs) != len(set(runs)) or set(runs) - set(data.runs):
        raise ValueError(f"Select unique runs from {data.runs}")
    if missing := [run for run in runs if run not in available]:
        raise DataError(f"Runs with no {needs}: {missing}")
    return data, runs


def _selection(values, default, allowed, name):
    selected = list(default if values is None else values)
    if not selected or len(selected) != len(set(selected)) or set(selected) - set(allowed):
        raise ValueError(f"{name} must be a nonempty unique selection from {list(allowed)}")
    return selected


def _fields(document):
    keys = _get(document, "protocol.profile_keys")
    return list(keys) if isinstance(keys, list) and keys else list(document["generation"]["fields"])


def _series(data, style, runs):
    """Run -> (color, marker): catalog order fixes both, style.colors overrides by run name."""
    order = data.runs
    return {
        run: (style.colors.get(run, COLORS[order.index(run) % len(COLORS)]), MARKERS[order.index(run) % len(MARKERS)])
        for run in runs
    }


def _legend(fig, data, style, runs, *, reference=None, lines=False):
    entries = {style.labels.get(run, data.labels[run]): markers for run, markers in _series(data, style, runs).items()}
    series_legend(fig, style, entries, reference_label=reference, lines=lines)


def _limits(frame, unit, style):
    """Percent axes are 0–100; a scalar axis starts at zero unless values are signed."""
    if style.xlim:
        return style.xlim
    if unit == "rate":
        return (0, 103)
    values = frame.to_numpy(float)
    values = values[np.isfinite(values)]
    if not values.size:
        return (0, 1)
    low, high = min(0.0, float(values.min())), max(float(values.max()), 0.0)
    span = (high - low) or 1.0
    return (low - 0.08 * span if low < 0 else 0, high + 0.08 * span)


def _table(data, name, records, caption, parameters, columns, labels=None, **kwargs):
    labels = {**(labels or {}), **data.labels}
    return PaperTable.build(data, name, records, caption, parameters, columns, labels=labels, **kwargs)


def _resumed(superseded):
    runs = [run for run, count in superseded.items() if count]
    if not runs:
        return ""
    return (
        f" Resumed or restarted runs ({', '.join(runs)}) rewrote overlapping steps; the later-written "
        f"value replaced {sum(superseded.values())} earlier rows."
    )


# --- evaluation scalars -------------------------------------------------------------


VALIDITY_LABELS = {
    "decode_valid": "Decode valid",
    "eos_present": "EOS present",
    "eos_terminal": "EOS terminal",
    "eos_valid": "EOS valid",
    "syntax_valid": "Syntax valid",
    "allowed_keys": "Allowed keys",
    "ordered_keys": "Ordered keys",
    "unique_keys": "Unique keys",
    "duplicate_keys": "Duplicate keys",
    "nonempty_values": "Nonempty values",
    "empty_values": "Empty values",
    "trailing_separator": "Trailing separator",
    "schema_valid": "Relaxed schema valid",
    "reference_schema_valid": "Reference-supported schema",
    "parse_valid": "Canonical parse",
    "strict_generation_valid": "Canonical + EOS",
    "reference_strict_generation_valid": "Reference-supported canonical + EOS",
    "text_round_trip": "Text round trip",
    "token_round_trip": "Token round trip",
    "complete_schema": "Complete schema",
}


def _scalar(label, unit, path, reference=None, gate=None):
    """(label, unit, value path, reference path, applicability path) of one evaluation scalar."""
    return label, unit, path, reference, gate


_SEMANTIC = "generation.semantic_consistency"
SCALARS = {
    "sliced_wasserstein": _scalar("Sliced Wasserstein (128 proj.)", "scalar", "representations.sliced_wasserstein_128"),
    "mean_drift": _scalar("Normalized mean drift", "scalar", "representations.normalized_mean_drift"),
    "std_error": _scalar("Diagonal std error", "scalar", "representations.diagonal_std_error"),
    "coordinate_std": _scalar(
        "Mean coordinate std",
        "scalar",
        "representations.generated_coordinate_std",
        "representations.reference_coordinate_std",
    ),
    "coordinate_mean": _scalar(
        "Mean coordinate mean",
        "scalar",
        "representations.generated_coordinate_mean",
        "representations.reference_coordinate_mean",
    ),
    "uniqueness": _scalar("Unique decoded texts", "rate", "generation.diversity.uniqueness_rate"),
    "largest_mode": _scalar("Largest exact-text mode", "rate", "generation.diversity.largest_mode_frequency"),
    **{flag: _scalar(label, "rate", f"generation.validity.{flag}.rate") for flag, label in VALIDITY_LABELS.items()},
    "exact_layout": _scalar("Exact requested layout", "rate", "conditioning_adherence.exact_ordered_layout_match_rate"),
    "field_set_match": _scalar("Requested field set", "rate", "conditioning_adherence.field_set_match_rate"),
    "signature_support": _scalar(
        "Schema signatures", "scalar", "generation.schema.signature_support", "generation.schema.reference_signature_support"
    ),
    "signature_tv": _scalar("Signature TV", "scalar", "generation.schema.signature_distance.total_variation"),
    "signature_js": _scalar("Signature JS (nats)", "scalar", "generation.schema.signature_distance.jensen_shannon_nats"),
    "signature_unseen": _scalar("Unseen signature mass", "rate", "generation.schema.signature_distance.unseen_mass"),
    "max_presence_gap": _scalar(
        "Max key-presence gap", "rate", "generation.schema.maximum_key_presence_absolute_difference"
    ),
    "identifier_collision": _scalar(
        "Any identifier collision",
        "rate",
        "generation.collisions.any_identifier_match_rate",
        gate="generation.collisions.evaluated",
    ),
    "near_collision": _scalar(
        "Near collision", "rate", "generation.collisions.near_collision_rate", gate="generation.collisions.evaluated"
    ),
    "age_consistent": _scalar(
        "Age matches dates",
        "rate",
        f"{_SEMANTIC}.age_matches_elapsed_years.exact_rate",
        f"{_SEMANTIC}.reference.age_matches_elapsed_years.exact_rate",
        f"{_SEMANTIC}.age_matches_elapsed_years.applicable",
    ),
    "date_order": _scalar(
        "Date after birth date",
        "rate",
        f"{_SEMANTIC}.date_not_before_date_of_birth.consistency_rate",
        f"{_SEMANTIC}.reference.date_not_before_date_of_birth.consistency_rate",
        f"{_SEMANTIC}.date_not_before_date_of_birth.applicable",
    ),
}
SCALAR_LABELS = {name: entry[0] for name, entry in SCALARS.items()}
SUMMARY_METRICS = (
    "sliced_wasserstein", "mean_drift", "std_error", "coordinate_std", "uniqueness", "largest_mode",
    "exact_layout", "signature_support", "signature_tv", "signature_unseen", "max_presence_gap",
)  # fmt: skip
VALIDITY_LADDER = (
    "decode_valid", "eos_valid", "syntax_valid", "allowed_keys", "ordered_keys", "schema_valid",
    "reference_schema_valid", "parse_valid", "strict_generation_valid", "reference_strict_generation_valid",
    "exact_layout", "field_set_match", "complete_schema",
)  # fmt: skip


def table_ddim_summary(data=None, *, runs="all", metrics=None):
    """Headline scalars of the held-out evaluation, one row per run and metric."""
    data, runs = _start(data, runs, needs="evaluation")
    metrics = _selection(metrics, SUMMARY_METRICS, SCALARS, "metrics")
    records = []
    for run in runs:
        document = data.evaluation(run)
        for metric in metrics:
            _, unit, path, reference, gate = SCALARS[metric]
            applicable = gate is None or _number(_get(document, gate)) > 0
            records.append(
                {
                    "run": run,
                    "metric": metric,
                    "unit": "%" if unit == "rate" else "",
                    "value": _shown(_get(document, path), unit) if applicable else np.nan,
                    "reference": _shown(_get(document, reference), unit) if reference and applicable else np.nan,
                    "samples": int(document["generation"]["profiles"]),
                }
            )
    return _table(
        data,
        "ddim_summary",
        records,
        "Held-out DDIM evaluation scalars per run; rates in percent of generated profiles, latent-fit "
        "statistics in the evaluator's units. Reference marks are the held-out cohort where the evaluator "
        "records one. Validity flags are separate diagnostics with a shared denominator, not a funnel; "
        "complete schema is structurally near zero because date and date of birth are alternatives. "
        "Collision and semantic rates are N/A when the evaluator had nothing to check. Uniqueness is not "
        "novelty against training data, and the sliced Wasserstein distance is a marginal, not a joint, "
        "fit. " + CONDITIONING,
        {"runs": runs, "metrics": metrics},
        [("run", "Run"), ("metric", "Metric"), ("value", "Value"), ("reference", "Reference"), ("unit", "Unit")],
        labels=SCALAR_LABELS,
    )


def plot_ddim_summary(data=None, *, style=None, percent=False, columns=4, **options):
    """One percent panel with metrics as rows, or one panel per metric with runs as markers."""
    data = data or _default_data()
    style = style or PaperStyle(width_pt=480)
    table = table_ddim_summary(data, **options)
    runs, metrics = table.parameters["runs"], table.parameters["metrics"]
    frame, series = table.data, _series(data, style, runs)
    with paper_style(style.dpi), rc(style):
        if percent:
            if any(SCALARS[metric][1] != "rate" for metric in metrics):
                raise ValueError("percent layout needs rate metrics only")
            fig, axes = grid(style, height=0.9 + 0.3 * len(metrics))
            ax = axes[0, 0]
            dot_rows(
                ax,
                frame,
                "value",
                "reference",
                style,
                rows=metrics,
                series=series,
                key="metric",
                series_key="run",
                row_label=SCALAR_LABELS.get,
            )
            ax.set_xlim(style.xlim or (0, 103))
            ax.set_xticks([0, 25, 50, 75, 100])
            ax.set_xlabel("Generated profiles (%)")
        else:
            fig, axes = grid(style, len(metrics), columns=columns, height=0.55 + 0.16 * len(runs))
            for ax, metric in zip(axes.flat, metrics):
                label, unit, *_ = SCALARS[metric]
                part = frame.loc[frame.metric.eq(metric)]
                dot_rows(
                    ax,
                    part,
                    "value",
                    "reference",
                    style,
                    rows=[metric],
                    series=series,
                    key="metric",
                    series_key="run",
                    row_label=lambda _: "",
                    fmt=".3g",
                )
                ax.set_xlabel(label + (" (%)" if unit == "rate" else ""))
                ax.set_xlim(_limits(part[["value", "reference"]], unit, style))
        _legend(fig, data, style, runs, reference="Reference" if frame.reference.notna().any() else None)
    table.parameters.update(percent=percent, columns=columns)
    return PaperPlot(fig, axes, table, style)


# --- per-field diagnostics ------------------------------------------------------------


def _distance(record):
    """The field's exact-value distance block, chosen by field type."""
    if record.get("type") == "categorical":
        return record.get("categorical_distribution", {})
    block = record.get("numeric_distribution" if record.get("type") == "numeric" else "string_distribution", {})
    return block.get("exact_value_distance", {})


def _field_metric(label, unit, extract):
    """(label, unit, extractor(record, schema, field) -> (value, reference)) of one per-field metric."""
    return label, unit, extract


FIELD_METRICS = {
    "presence": _field_metric(
        "Present",
        "rate",
        lambda r, s, f: (r.get("presence_rate"), s.get("reference_key_presence_rates", {}).get(f)),
    ),
    "format": _field_metric("Format valid", "rate", lambda r, s, f: (r.get("format_valid_rate"), None)),
    "range": _field_metric("Range valid", "rate", lambda r, s, f: (r.get("range_valid_rate"), None)),
    "uniqueness": _field_metric("Unique values", "rate", lambda r, s, f: (r.get("uniqueness_rate"), None)),
    "largest_mode": _field_metric("Largest mode", "rate", lambda r, s, f: (r.get("largest_mode_frequency"), None)),
    "entropy": _field_metric("Entropy (nats)", "scalar", lambda r, s, f: (r.get("entropy_nats"), None)),
    "support": _field_metric(
        "Categorical support",
        "scalar",
        lambda r, s, f: (_get(r, "categorical_distribution.support"), _get(r, "categorical_distribution.reference_support")),
    ),
    "tv": _field_metric("Value TV", "scalar", lambda r, s, f: (_distance(r).get("total_variation"), None)),
    "js": _field_metric("Value JS (nats)", "scalar", lambda r, s, f: (_distance(r).get("jensen_shannon_nats"), None)),
    "unseen": _field_metric("Unseen value mass", "rate", lambda r, s, f: (_distance(r).get("unseen_mass"), None)),
    "shape_tv": _field_metric(
        "Shape TV", "scalar", lambda r, s, f: (_get(r, "string_distribution.shape_distance.total_variation"), None)
    ),
    "shape_js": _field_metric(
        "Shape JS (nats)",
        "scalar",
        lambda r, s, f: (_get(r, "string_distribution.shape_distance.jensen_shannon_nats"), None),
    ),
    "shape_unseen": _field_metric(
        "Unseen shape mass", "rate", lambda r, s, f: (_get(r, "string_distribution.shape_distance.unseen_mass"), None)
    ),
    "smd": _field_metric(
        "Standardized mean difference",
        "scalar",
        lambda r, s, f: (_get(r, "numeric_distribution.standardized_mean_difference"), None),
    ),
    "std_ratio": _field_metric("Std ratio", "scalar", lambda r, s, f: (_get(r, "numeric_distribution.std_ratio"), None)),
    "length": _field_metric(
        "Mean length (chars)",
        "scalar",
        lambda r, s, f: (_get(r, "string_distribution.length.mean"), _get(r, "string_distribution.reference_length.mean")),
    ),
}
FIELD_LABELS = {name: entry[0] for name, entry in FIELD_METRICS.items()}
FIELD_DEFAULTS = ("presence", "format", "range", "tv")


def table_ddim_fields(data=None, *, runs="all", fields="all", metrics=None):
    """Per-field diagnostics of the held-out evaluation; undefined metrics for a type are NaN."""
    data, runs = _start(data, runs, needs="evaluation")
    metrics = _selection(metrics, FIELD_DEFAULTS, FIELD_METRICS, "metrics")
    records, selected = [], None
    for run in runs:
        document = data.evaluation(run)
        available = _fields(document)
        chosen = available if fields == "all" else list(fields)
        if fields != "all" and (not chosen or len(chosen) != len(set(chosen)) or set(chosen) - set(available)):
            raise ValueError(f"Select unique fields from {available}")
        if selected is None:
            selected = chosen
        elif chosen != selected:
            raise DataError("Selected runs evaluate different field sets; select fields explicitly")
        schema = document["generation"]["schema"]
        for field in chosen:
            record = document["generation"]["fields"][field]
            for metric in metrics:
                _, unit, extract = FIELD_METRICS[metric]
                value, reference = extract(record, schema, field)
                records.append(
                    {
                        "run": run,
                        "field": field,
                        "metric": metric,
                        "type": record.get("type"),
                        "unit": "%" if unit == "rate" else "",
                        "value": _shown(value, unit),
                        "reference": _shown(reference, unit),
                        "present": int(record["presence"]),
                    }
                )
    return _table(
        data,
        "ddim_fields",
        records,
        "Per-field diagnostics of decoded DDIM samples against the held-out reference cohort. Presence is "
        "over all generated profiles, with the reference cohort's key presence as the mark; format, range, "
        "uniqueness, mode and entropy are conditional on the field being present. Distances compare "
        "generated values with the matching reference marginal: exact values (near-one TV is expected for "
        "high-cardinality identity strings unless the generator reproduces reference values), character-class "
        "shapes for strings, mean and spread for numbers. A metric the field's type does not define is N/A. "
        + CONDITIONING,
        {"runs": runs, "fields": selected, "metrics": metrics},
        [
            ("run", "Run"),
            ("field", "Field"),
            ("metric", "Metric"),
            ("value", "Value"),
            ("reference", "Reference"),
            ("unit", "Unit"),
            ("present", "Present N"),
        ],
        labels={**{field: pretty(field) for field in selected}, **FIELD_LABELS},
    )


def plot_ddim_fields(data=None, *, style=None, columns=None, **options):
    """One panel per metric, fields as rows, runs as markers, reference ticks where defined."""
    data = data or _default_data()
    style = style or PaperStyle(width_pt=480)
    table = table_ddim_fields(data, **options)
    runs, fields, metrics = (table.parameters[key] for key in ("runs", "fields", "metrics"))
    series = _series(data, style, runs)
    columns = min(len(metrics), columns or len(metrics))
    with paper_style(style.dpi), rc(style):
        fig, axes = grid(style, len(metrics), columns=columns, height=0.9 + 0.21 * len(fields))
        for index, (ax, metric) in enumerate(zip(axes.flat, metrics)):
            label, unit, _ = FIELD_METRICS[metric]
            part = table.data.loc[table.data.metric.eq(metric)]
            dot_rows(ax, part, "value", "reference", style, rows=fields, series=series, series_key="run", fmt=".2f")
            ax.set_xlabel(label + (" (%)" if unit == "rate" else ""))
            ax.set_xlim(_limits(part[["value", "reference"]], unit, style))
            if unit == "rate":
                ax.set_xticks([0, 25, 50, 75, 100])
            if index % columns:
                ax.set_yticklabels([])
        _legend(fig, data, style, runs, reference="Reference" if table.data.reference.notna().any() else None)
    table.parameters["columns"] = columns
    return PaperPlot(fig, axes, table, style)


# --- field dependencies ---------------------------------------------------------------


def _pair_label(pair):
    return " / ".join(pretty(part) for part in str(pair).split("|"))


def table_ddim_dependencies(data=None, *, runs="all", pairs="all"):
    """Mutual information and joint distance of the evaluator's field pairs."""
    data, runs = _start(data, runs, needs="evaluation")
    records, selected = [], None
    for run in runs:
        dependencies = data.evaluation(run)["generation"]["dependencies"]
        available = list(dependencies)
        chosen = available if pairs == "all" else list(pairs)
        if pairs != "all" and (not chosen or len(chosen) != len(set(chosen)) or set(chosen) - set(available)):
            raise ValueError(f"Select unique pairs from {available}")
        if selected is None:
            selected = chosen
        elif chosen != selected:
            raise DataError("Selected runs measure different field pairs; select pairs explicitly")
        for pair in chosen:
            record = dependencies[pair]
            records.append(
                {
                    "run": run,
                    "pair": pair,
                    "count": int(record["count"]),
                    "coverage_pct": _shown(record.get("coverage_rate"), "rate"),
                    "nmi": _number(record.get("normalized_mutual_information")),
                    "reference_nmi": _number(_get(record, "reference.normalized_mutual_information")),
                    "mi_nats": _number(record.get("mutual_information_nats")),
                    "reference_mi_nats": _number(_get(record, "reference.mutual_information_nats")),
                    "joint_tv": _number(_get(record, "joint_distance.total_variation")),
                    "joint_js": _number(_get(record, "joint_distance.jensen_shannon_nats")),
                    "unseen_pct": _shown(_get(record, "joint_distance.unseen_mass"), "rate"),
                }
            )
    return _table(
        data,
        "ddim_dependencies",
        records,
        "Dependence between generated field pairs versus the held-out reference cohort. Normalized mutual "
        "information is computed over profiles where both fields are present (coverage), joint total "
        "variation and unseen mass compare the generated joint distribution with the reference joint. A "
        "retained but weaker dependence with mass on unseen pairs is the typical failure mode; none of these "
        "statistics supports a causal reading. " + CONDITIONING,
        {"runs": runs, "pairs": selected},
        [
            ("run", "Run"),
            ("pair", "Field pair"),
            ("count", "N"),
            ("coverage_pct", "Coverage %"),
            ("nmi", "NMI"),
            ("reference_nmi", "Ref. NMI"),
            ("joint_tv", "Joint TV"),
            ("unseen_pct", "Unseen %"),
        ],
        labels={pair: _pair_label(pair) for pair in selected},
    )


def plot_ddim_dependencies(data=None, *, style=None, **options):
    data = data or _default_data()
    style = style or PaperStyle(width_pt=480)
    table = table_ddim_dependencies(data, **options)
    runs, pairs = table.parameters["runs"], table.parameters["pairs"]
    series = _series(data, style, runs)
    with paper_style(style.dpi), rc(style):
        fig, axes = grid(style, 2, columns=2, height=0.95 + 0.3 * len(pairs))
        for ax, value, reference, label in (
            (axes[0, 0], "nmi", "reference_nmi", "Normalized mutual information"),
            (axes[0, 1], "joint_tv", None, "Joint total variation"),
        ):
            dot_rows(
                ax,
                table.data,
                value,
                reference,
                style,
                rows=pairs,
                series=series,
                key="pair",
                series_key="run",
                row_label=_pair_label,
                fmt=".2f",
            )
            ax.set_xlim(style.xlim or (0, 1.03))
            ax.set_xlabel(label)
        axes[0, 1].set_yticklabels([])
        _legend(fig, data, style, runs, reference="Reference")
    return PaperPlot(fig, axes, table, style)


# --- training history ------------------------------------------------------------------


def table_ddim_curves(data=None, *, runs="all", metrics=None, x="step", smooth=1):
    """Per-run summary of history metrics; the exact and smoothed curves travel in `.curves.csv`."""
    data, runs = _start(data, runs, needs="history")
    metrics = list(metrics if metrics is not None else CURVE_METRICS)
    if not metrics or len(metrics) != len(set(metrics)) or not all(isinstance(m, str) and m for m in metrics):
        raise ValueError("metrics must be a nonempty unique list of history keys")
    if x not in {"step", "epoch"}:
        raise ValueError("x must be step or epoch")
    if not isinstance(smooth, int) or isinstance(smooth, bool) or smooth < 1:
        raise ValueError("smooth must be a positive integer window")
    curves, summaries, superseded = [], [], {}
    for run in runs:
        history, superseded[run] = data.history(run)
        for metric in metrics:
            part = history.loc[history.metric.eq(metric)].sort_values("step")
            if x == "epoch":
                part = part.loc[np.isfinite(part.epoch)]
            summary = {"run": run, "metric": metric, "points": len(part)}
            if part.empty:
                summaries.append({**summary, "first": np.nan, "last": np.nan, "min": np.nan, "argmin_step": None})
                continue
            values = part.value.to_numpy(float)
            smoothed = (
                pd.Series(values).rolling(smooth, center=True, min_periods=1).mean().to_numpy() if smooth > 1 else values
            )
            curves.append(
                pd.DataFrame(
                    {
                        "run": run,
                        "step": part.step.to_numpy(),
                        "epoch": part.epoch.to_numpy(),
                        "metric": metric,
                        "value": values,
                        "smoothed": smoothed,
                    }
                )
            )
            summaries.append(
                {
                    **summary,
                    "first": values[0],
                    "last": values[-1],
                    "min": float(values.min()),
                    "argmin_step": int(part.step.to_numpy()[int(values.argmin())]),
                }
            )
    if not curves:
        raise DataError(f"No selected run records {metrics}")
    return _table(
        data,
        "ddim_curves",
        summaries,
        f"Training-history metrics per run against the optimizer {x}; first, last and minimum recorded "
        f"values, with the exact and smoothed (window {smooth}) curves in the accompanying curves CSV. "
        "ddim/* values are training-batch diagnostics, eval_* values are the trainer's periodic validation "
        "on a small fixed cohort, and ddim_monitor/* rates are decoded fixed-noise samples of the monitor "
        "cohort: none is the held-out evaluation, and eval_sliced_wasserstein is not comparable to the "
        "evaluation's 10,000-row sliced_wasserstein_128. A run that never recorded a metric is N/A."
        + _resumed(superseded),
        {"runs": runs, "metrics": metrics, "x": x, "smooth": smooth, "superseded_rows": superseded},
        [
            ("run", "Run"),
            ("metric", "Metric"),
            ("points", "Points"),
            ("first", "First"),
            ("last", "Last"),
            ("min", "Min"),
            ("argmin_step", "Argmin step"),
        ],
        extra={".curves.csv": pd.concat(curves, ignore_index=True)},
    )


def plot_ddim_curves(data=None, *, style=None, columns=None, logy=(), percent=False, **options):
    """One panel per metric, one line per run; smoothed on top of the faint exact curve."""
    data = data or _default_data()
    style = style or PaperStyle(width_pt=480)
    table = table_ddim_curves(data, **options)
    runs, metrics, x, smooth = (table.parameters[key] for key in ("runs", "metrics", "x", "smooth"))
    logy = set(logy or ())
    if logy - set(metrics):
        raise ValueError(f"logy must name selected metrics; unknown {sorted(logy - set(metrics))}")
    curves, series = table.extra[".curves.csv"], _series(data, style, runs)
    columns = min(len(metrics), columns or len(metrics))
    with paper_style(style.dpi), rc(style):
        fig, axes = grid(style, len(metrics), columns=columns, height=2.0)
        for ax, metric in zip(axes.flat, metrics):
            for run, (color, _) in series.items():
                part = curves.loc[curves.run.eq(run) & curves.metric.eq(metric)]
                if part.empty:
                    continue
                scale = 100 if percent else 1
                exact, smoothed = part.value.to_numpy() * scale, part.smoothed.to_numpy() * scale
                if metric in logy:
                    exact = np.where(exact > 0, exact, np.nan)
                    smoothed = np.where(smoothed > 0, smoothed, np.nan)
                if smooth > 1:
                    ax.plot(part[x], exact, color=color, linewidth=0.6 * style.linewidth, alpha=SHADING_ALPHA)
                ax.plot(part[x], smoothed, color=color, linewidth=style.linewidth)
            ax.set_title(style.labels.get(metric, metric), loc="left", fontsize=style.font_size - 1)
            ax.set_xlabel("Optimizer step" if x == "step" else "Epoch")
            if metric in logy:
                ax.set_yscale("log")
            if percent:
                ax.set_ylim(style.ylim or (0, 100.5))
            elif style.ylim:
                ax.set_ylim(style.ylim)
            if style.xlim:
                ax.set_xlim(style.xlim)
            ax.grid(axis="y")
        _legend(fig, data, style, runs, lines=True)
    table.parameters.update(columns=columns, logy=sorted(logy), percent=percent)
    return PaperPlot(fig, axes, table, style)


def table_ddim_monitor_format(data=None, *, runs="all", fields="all", checks=None):
    """Per-field monitor format rates at each run's latest monitor step; unrecorded is N/A."""
    data, runs = _start(data, runs, needs="history")
    checks = _selection(checks, MONITOR_CHECKS, MONITOR_CHECKS, "checks")
    latest, recorded, superseded = {}, [], {}
    for run in runs:
        history, superseded[run] = data.history(run)
        monitor = history.loc[history.metric.str.startswith(MONITOR_PREFIX)]
        if monitor.empty:
            latest[run] = (None, {})
            continue
        step = int(monitor.step.max())
        values = dict(zip(monitor.loc[monitor.step.eq(step)].metric, monitor.loc[monitor.step.eq(step)].value))
        table = {}
        for metric, value in values.items():
            parts = metric[len(MONITOR_PREFIX) :].split("/")
            field, name = ("all", parts[0]) if len(parts) == 1 else (parts[0], parts[1])
            table.setdefault(field, {})[name] = value
            if field != "all" and field not in recorded:
                recorded.append(field)
        latest[run] = (step, table)
    if fields == "all":
        selected = ["all", *recorded]
    else:
        selected = list(fields)
        if not selected or len(selected) != len(set(selected)):
            raise ValueError("fields must be a nonempty unique list")
        if unknown := [field for field in selected if field != "all" and field not in recorded]:
            raise DataError(f"No selected run recorded monitor format rates for {unknown}")
    records = []
    for run in runs:
        step, table = latest[run]
        for field in selected:
            for check in checks:
                entry = table.get(field, {})
                records.append(
                    {
                        "run": run,
                        "field": field,
                        "check": check,
                        "step": step,
                        "values": int(entry["values"]) if "values" in entry else None,
                        "rate_pct": _shown(entry.get(check), "rate"),
                    }
                )
    unrecorded = [run for run, (step, _) in latest.items() if step is None]
    return _table(
        data,
        "ddim_monitor_format",
        records,
        "Format validity of the values decoded from the fixed-noise monitor cohort at each run's latest "
        "monitor step, per identifier field and pooled over fields. Template, relaxed and region rates "
        "check character-class shape against the corpus inventory; the semantic rate checks the field's "
        "rule (checksum, calendar date) over the checkable values only. Samples are generated from noise, "
        "so there is no target to match and no exact-recovery claim. A run whose history predates the "
        "per-field monitor shows not recorded, never zero"
        + (f" ({', '.join(unrecorded)})." if unrecorded else ".")
        + _resumed(superseded),
        {"runs": runs, "fields": selected, "checks": checks, "superseded_rows": superseded},
        [
            ("run", "Run"),
            ("field", "Field"),
            ("check", "Check"),
            ("step", "Step"),
            ("values", "Values"),
            ("rate_pct", "Rate %"),
        ],
        labels={**{field: pretty(field) for field in selected}, **MONITOR_LABELS},
    )


def plot_ddim_monitor_format(data=None, *, style=None, columns=None, **options):
    """One fields-by-checks heatmap per run."""
    data = data or _default_data()
    style = style or PaperStyle(width_pt=480)
    table = table_ddim_monitor_format(data, **options)
    runs, fields, checks = (table.parameters[key] for key in ("runs", "fields", "checks"))
    columns = min(len(runs), columns or len(runs))
    with paper_style(style.dpi), rc(style):
        fig, axes = grid(style, len(runs), columns=columns, height=0.9 + 0.2 * len(fields))
        for ax, run in zip(axes.flat, runs):
            part = table.data.loc[table.data.run.eq(run)]
            matrix = part.pivot(index="field", columns="check", values="rate_pct").reindex(index=fields, columns=checks)
            heatmap(
                ax,
                matrix.to_numpy(float),
                [style.labels.get(field, MONITOR_LABELS.get(field, pretty(field))) for field in fields],
                [style.labels.get(check, MONITOR_LABELS[check]) for check in checks],
                fmt=".0f",
            )
            step = part.step.dropna()
            ax.set_title(
                style.labels.get(run, data.labels[run])
                + (f" · step {int(step.iloc[0])}" if len(step) else " · not recorded"),
                loc="left",
                fontsize=style.font_size - 1,
            )
    table.parameters["columns"] = columns
    return PaperPlot(fig, axes, table, style)


NAMES = ("ddim_summary", "ddim_fields", "ddim_dependencies", "ddim_curves", "ddim_monitor_format")
# Recipe configurations of the same visual, rendered under their own output names.
ALIASES = {
    "ddim_validity": "ddim_summary",
    "ddim_field_distributions": "ddim_fields",
    "ddim_validation_curves": "ddim_curves",
    "ddim_monitor_curves": "ddim_curves",
}
PLOTS = {name: globals()[f"plot_{name}"] for name in NAMES}
TABLES = {name: globals()[f"table_{name}"] for name in NAMES}
for _alias, _target in ALIASES.items():
    PLOTS[_alias], TABLES[_alias] = PLOTS[_target], TABLES[_target]
