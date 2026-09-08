"""Independent checks against the supplied narrative report's numeric tables.

Report values are rounded; the renderer always retains the original CSV values.
This audit never overwrites a metric to make it agree with the report.
"""

from __future__ import annotations

import re

import numpy as np

from .data import MEAN, SHUFFLED, Bundle, DataError


def clean(text):
    return text.strip().replace("`", "").replace("**", "")


def audit_lineage_report(b: Bundle) -> dict:
    path = b.config["data_root"] / "context/10M_vae_smaller_beta_lineage.md"
    section, subsection, subset, field = "", "", None, None
    headers = []
    diversity_metric = "effective_support"
    checked = 0
    differences = []
    stage_epochs = {s["label"]: s["epoch"] for s in b.stages}

    def compare(reported, actual, line_number, description):
        nonlocal checked
        reported = clean(reported).replace(",", "")
        if reported == "—":
            return
        match = re.match(r"^([+-]?\d+(?:\.\d+)?)", reported)
        if not match:
            return
        literal = match[1]
        precision = len(literal.split(".")[1]) if "." in literal else 0
        tolerance = 0.5 * 10**-precision + 1e-10
        value = float(literal)
        checked += 1
        if not np.isfinite(actual) or abs(float(actual) - value) > tolerance:
            differences.append(
                {
                    "line": line_number,
                    "metric": description,
                    "report": value,
                    "artifact": float(actual),
                }
            )

    matrix_metrics = {
        "4": ("field_accuracy", "value_accuracy"),
        "5.1": ("field_format", "template_match_rate"),
        "5.2": ("field_format", "region_template_match_rate"),
        "5.3": ("field_format", "relaxed_template_match_rate"),
        "6": ("field_format", "exact_value_match_rate"),
    }
    posterior_metrics = {
        "KL / profile (nats)": "kl_per_profile_mean",
        "KL / dimension": "kl_per_dimension",
        "mean posterior std": "posterior_std_mean",
        "min posterior std": "posterior_std_minimum",
        "max posterior std": "posterior_std_maximum",
        "mean ‖mu‖": "mean_l2_norm",
        "mean Var_x(mu)": "mean_variance_of_mu",
        "mean E_x[sigma^2]": "mean_expected_sigma_squared",
        "mean aggregate variance": "aggregate_variance_mean",
        "active dims by Var(mu)>0.01": "active_dimensions_variance_of_mu",
        "active dims by coord KL>0.01": "active_dimensions_coordinate_kl",
    }
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if match := re.match(r"^## (\d+)\.", line):
            section = match[1]
            subsection = section
            subset = None
            diversity_metric = "effective_support"
        if match := re.match(r"^### (\d+\.\d+)", line):
            subsection = match[1]
        if line.startswith(("#", "**")):
            for name in b.subsets:
                if re.search(r"\b" + re.escape(name) + r"\b", line):
                    subset = name
        if section == "7" and line.startswith("###"):
            # The heading names the checksum field. Match the run's own scored
            # fields instead of falling back to one the schema may have
            # dropped, which would file the rows under the wrong field.
            field = next((name for name in b.identifiers if name in line), None)
        if section == "8" and line.startswith("Distinct-value counts"):
            diversity_metric = "distinct_values"
        if section == "8" and line.startswith("###"):
            diversity_metric = "effective_support"
        if not line.startswith("|") or not subset:
            continue
        cells = [clean(v) for v in line.strip().strip("|").split("|")]
        if all(re.fullmatch(r"[:\- ]+", c) for c in cells):
            continue
        if cells[0] in ("field", "run", "flag", "metric"):
            headers = cells
            continue
        if not headers:
            continue
        if section in ("4", "5", "6", "8", "9", "10"):
            if section == "8":
                table, metric = "field_diversity", diversity_metric
            elif section == "9":
                table, metric = "validity", "rate"
            elif section == "10":
                table, metric = "posterior_summary", posterior_metrics.get(cells[0])
                if metric is None:
                    continue
            else:
                table, metric = matrix_metrics.get(
                    subsection, matrix_metrics.get(section, (None, None))
                )
            if table is None:
                continue
            for header, value in zip(headers[1:], cells[1:]):
                route = MEAN
                epoch = stage_epochs.get(header)
                if header.startswith("target"):
                    epoch, route = b.final, "target"
                elif header.startswith("shuffled"):
                    epoch, route = b.final, SHUFFLED
                elif header == "value_tokens":
                    epoch = b.final
                if epoch is None:
                    continue
                filters = {"subset": subset, "epoch": epoch}
                if table != "posterior_summary":
                    filters.update(route=route)
                    filters["flag" if table == "validity" else "field"] = cells[0]
                actual = b.row(table, **filters)[
                    "value_tokens" if header == "value_tokens" else metric
                ]
                compare(
                    value, actual, line_number, f"{subset}/{cells[0]}/{header}/{metric}"
                )
        elif section == "3" and cells[0] in stage_epochs:
            row = b.row(
                "route_summary",
                subset=subset,
                epoch=stage_epochs[cells[0]],
                route=cells[1],
            )
            metrics = [
                "ce_per_token",
                "overall_accuracy",
                "key_accuracy",
                "value_accuracy",
                "full_exact_count",
                "value_exact_count",
                "eos_accuracy",
            ]
            for value, metric in zip(cells[2:], metrics):
                compare(
                    value,
                    row[metric],
                    line_number,
                    f"{subset}/{cells[0]}/{cells[1]}/{metric}",
                )
        elif section == "7" and cells[0] in stage_epochs and field is not None:
            # `field is None` means the heading named a field this schema no
            # longer scores (an older report's IBAN section, say); skip its
            # rows rather than compare them against another field's numbers.
            for position, route in [
                (1, "target"),
                (2, MEAN),
                (3, "posterior_draw_0"),
                (4, SHUFFLED),
            ]:
                row = b.row(
                    "field_format",
                    subset=subset,
                    epoch=stage_epochs[cells[0]],
                    route=route,
                    field=field,
                )
                compare(
                    cells[position],
                    row.checksum_valid_rate,
                    line_number,
                    f"{subset}/{field}/{cells[0]}/{route}",
                )
            row = b.row(
                "field_format",
                subset=subset,
                epoch=stage_epochs[cells[0]],
                route=MEAN,
                field=field,
            )
            compare(
                cells[5],
                row.checksum_checked,
                line_number,
                f"{subset}/{field}/{cells[0]}/checked",
            )
        elif section == "11" and cells[0] in stage_epochs:
            row = b.row("retrieval", subset=subset, epoch=stage_epochs[cells[0]])
            for value, metric in zip(
                cells[1:],
                [
                    "cohort_size",
                    "retrieval_accuracy",
                    "minimum_margin",
                    "mean_margin",
                    "strict_diagonal",
                ],
            ):
                compare(
                    value, row[metric], line_number, f"{subset}/{cells[0]}/{metric}"
                )
    if checked < 2000:
        raise DataError(
            f"Lineage report audit unexpectedly covered only {checked} cells"
        )
    return {
        "source": str(path),
        "checked_numeric_cells": checked,
        "differences": differences,
        "policy": "Compare at the report's displayed precision; CSV is authoritative. Narrative/causal interpretations are not treated as numeric evidence.",
    }
