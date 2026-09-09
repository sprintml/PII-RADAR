"""Main-paper messages and comprehensive appendix views of one training lineage.

Stages may change objective along the way: autoencoder checkpoints carry their
deterministic code on the posterior-mean route and have no posterior tables
(see data.ROUTE_ALIASES), so posterior views cover the variational stages only.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import MEAN, SHUFFLED, Bundle
from .export import Writer
from .style import (
    BLUE,
    COLORS,
    GRAY,
    HEATMAP_CMAP,
    INK,
    ONECOL,
    RED,
    SUBSET_COLORS,
    SUBSET_LABELS,
    SUBSET_MARKERS,
    SUPPORT_CMAP,
    epoch_axis,
    figure,
    heatmap,
    panel,
    pretty,
    subset_line,
)

PROTOCOL = "Held-out reconstruction of 10,000 profiles per subset; one bidirectional argmax pass at source canvas lengths."
IDENTIFIER_NOTE = "Diversity describes reconstructions across encoded held-out profiles, not unconditional samples; matching marginal support does not establish distributional equality or privacy."
ROUTE_NOTE = "At autoencoder stages the posterior-mean route is the deterministic code and the shuffled route its mismatched-code control."
DELTAS = [
    ("field_accuracy", "value_accuracy", "Acc"),
    ("field_format", "template_match_rate", "Shape"),
    ("field_format", "exact_value_match_rate", "Exact"),
]


def series(b: Bundle, table: str, metric: str, subset: str, **filters):
    return (
        b.select(table, subset=subset, **filters).set_index("epoch").reindex(b.epochs)[metric].to_numpy(float)
    )


def lineage_note(b: Bundle) -> str:
    spans = "; ".join(
        f"{name}: epoch {epochs[0]}" if len(epochs) == 1 else f"{name}: epochs {epochs[0]}–{epochs[-1]}"
        for name, epochs in b.phases
    )
    return f"Stages ({spans}). " + b.config["vae"].get("note", "")


def milestones(b: Bundle) -> list[int]:
    """First checkpoint, the last one before the objective changed (else the middle), and the final one."""
    deterministic = [s["epoch"] for s in b.stages if not b.is_variational(s["label"])]
    middle = deterministic[-1] if deterministic and deterministic[-1] != b.final else b.epochs[len(b.epochs) // 2]
    return list(dict.fromkeys([b.epochs[0], middle, b.final]))


def wilson(rate, count, z=1.959963984540054):
    """Binomial Wilson interval using the metric's actual checkable denominator."""
    if count <= 0 or not np.isfinite(rate):
        return np.nan, np.nan
    denominator = 1 + z * z / count
    center = (rate + z * z / (2 * count)) / denominator
    half = z * np.sqrt(rate * (1 - rate) / count + z * z / (4 * count * count)) / denominator
    return (0 if rate == 0 else max(0, center - half)), (1 if rate == 1 else min(1, center + half))


def main_reconstruction(b: Bundle, w: Writer):
    fig, axes = figure(cols=3, height=2.75, title="Reconstruction and code use along the lineage")
    definitions = [
        ("Value-token accuracy", "route_summary", "value_accuracy", {"route": MEAN}),
        ("Serialization validity", "validity", "rate", {"route": MEAN, "flag": "parse_valid"}),
        ("Cross-loss retrieval", "retrieval", "mean_margin", {}),
    ]
    for i, (title, table, metric, filters) in enumerate(definitions):
        ax = axes[0, i]
        panel(ax, "abc"[i], title)
        for subset in b.subsets:
            scale = 1 if table == "retrieval" else 100
            subset_line(ax, b.x, scale * series(b, table, metric, subset, **filters), subset)
            if i == 0:
                ax.plot(
                    b.x,
                    100 * series(b, table, metric, subset, route=SHUFFLED),
                    color=SUBSET_COLORS[subset],
                    linestyle="--",
                    linewidth=1,
                )
            if i == 1:
                ax.plot(
                    b.x,
                    100 * series(b, table, metric, subset, route=MEAN, flag="schema_valid"),
                    color=SUBSET_COLORS[subset],
                    linestyle=":",
                    linewidth=1,
                )
        ax.set_ylabel("Accuracy (%)" if i == 0 else "Profiles (%)" if i == 1 else "Mean margin (nats/token)")
        if i == 0:
            ax.legend(loc="center left")
            ax.text(0.05, 0.3, "Dashed: shuffled control", transform=ax.transAxes, fontsize=6.5, color=GRAY)
        if i == 1:
            ax.text(
                0.05, 0.06, "Dotted: schema valid; solid: canonical parse", transform=ax.transAxes, fontsize=6.3, color=GRAY
            )
        if i == 2:
            retrieval = b.tables["retrieval"]
            cohort = int(retrieval.cohort_size.iloc[0])
            if retrieval.retrieval_accuracy.eq(1).all():
                ax.text(0.04, 0.06, f"{cohort}/{cohort} retrieval at every stage", transform=ax.transAxes, fontsize=6.3)
            ax.set_ylim(0, None)
        epoch_axis(ax, b, percent=i < 2)
    w.figure(
        "main",
        "reconstruction_and_latent_use",
        fig,
        PROTOCOL
        + " Dashed lines are mismatched-code controls. In (b) solid lines are canonical validity (exact text/token round trips, not equality to the input profile) and dotted lines schema validity. Retrieval is restricted to the equal-length cohort; it does not establish exact identifier recovery. "
        + ROUTE_NOTE
        + " "
        + lineage_note(b),
        data=b.tables["route_summary"],
    )


def main_identifiers(b: Bundle, w: Writer):
    fields = sorted(
        b.identifiers,
        key=lambda f: (
            b.row("field_diversity", subset=b.subsets[0], epoch=b.final, field=f, route=MEAN).effective_support
            / b.row("field_diversity", subset=b.subsets[0], epoch=b.final, field=f, route="target").effective_support
        ),
    )
    fig, axes = figure(
        cols=3,
        height=max(3.2, 0.3 * len(fields) + 1.2),
        title="Identifier shape, diversity and exact recovery at the final checkpoint",
        sharey=True,
        gridspec_kw={"width_ratios": [1.2, 1.05, 1.05]},
    )
    specs = [
        ("Shape", "field_format", "template_match_rate", 100),
        ("Diversity", "field_diversity", "effective_support", 1),
        ("Exact recovery", "field_format", "exact_value_match_rate", 100),
    ]
    records = []
    uncovered = []
    y = np.arange(len(fields))
    for i, (title, table, metric, scale) in enumerate(specs):
        ax = axes[0, i]
        panel(ax, "abc"[i], title)
        for s, subset in enumerate(b.subsets):
            target = (
                b.select(table, subset=subset, epoch=b.final, route="target")
                .set_index("field")
                .reindex(fields)[metric]
                .to_numpy(float)
            )
            predicted = (
                b.select(table, subset=subset, epoch=b.final, route=MEAN)
                .set_index("field")
                .reindex(fields)[metric]
                .to_numpy(float)
            )
            if i == 0:
                uncovered += [f"{SUBSET_LABELS[subset]} {pretty(f)}" for f, t in zip(fields, target) if t == 0]
                predicted = np.where(target > 0, predicted, np.nan)
                target = np.where(target > 0, target, np.nan)
                ax.scatter(
                    target * scale,
                    y + (s - 0.5) * 0.23,
                    marker="|",
                    color=SUBSET_COLORS[subset],
                    alpha=0.7,
                    s=28,
                    zorder=3,
                )
            elif i == 1:
                predicted = predicted / target
            ax.scatter(
                predicted * scale,
                y + (s - 0.5) * 0.23,
                color=SUBSET_COLORS[subset],
                marker=SUBSET_MARKERS[subset],
                s=18,
                label=SUBSET_LABELS[subset],
                zorder=4,
            )
            for field, value, reference in zip(fields, predicted, target):
                records.append(
                    {"subset": subset, "field": field, "metric": metric, "plotted_value": value * scale, "target": reference}
                )
        ax.set_yticks(y, [pretty(f) for f in fields])
        ax.grid(axis="both", linewidth=0.25)
        ax.set_ylim(len(fields) - 0.5, -0.8)
        ax.set_xlim((-0.04, 1.10) if i == 1 else (-3, 104))
        ax.set_xlabel(["Template match (%)", "Support / target support", "Whole-value match (%)"][i])
        if i == 1:
            ax.axvline(1, color=GRAY, linestyle="--", linewidth=0.8)
            ax.set_xticks([0, 0.5, 1])
            ax.legend(loc="lower left", bbox_to_anchor=(0.03, 0.25), facecolor="white", frameon=True, edgecolor="none")
        else:
            ax.set_xticks([0, 50, 100])
    omitted = f" ({', '.join(uncovered)})" if uncovered else ""
    w.figure(
        "main",
        "identifier_diversity_and_fidelity",
        fig,
        f"Epoch {b.final}, posterior mean; all {len(fields)} identifier fields, sorted by the {SUBSET_LABELS[b.subsets[0]]} support ratio. Short vertical marks in (a) are the target inventory coverage; unavailable coverage is omitted{omitted}. Effective support is exp(entropy); the line at one is the target ratio. Exact recovery is whole-string equality. "
        + IDENTIFIER_NOTE,
        data=pd.DataFrame(records),
    )


def main_posterior(b: Bundle, w: Writer):
    if not b.variational_epochs:
        return
    positions = [b.epochs.index(e) for e in b.variational_epochs]
    fig, axes = figure(cols=3, height=2.8, title="Posterior geometry at the variational stages")
    for i, (metric, title, ylabel) in enumerate(
        [
            ("kl_per_profile_mean", "Information rate", "KL per profile (nats)"),
            ("posterior_std_mean", "Conditional noise", "Mean posterior std"),
            ("aggregate_variance_mean", "Prior scale", "Mean aggregate variance"),
        ]
    ):
        ax = axes[0, i]
        panel(ax, "abc"[i], title)
        for subset in b.subsets:
            values = series(b, "posterior_summary", metric, subset)[positions]
            subset_line(ax, positions, values, subset)
        ax.set_ylabel(ylabel)
        if i:
            ax.set_yscale("log")
            ax.axhline(1, color=GRAY, linestyle="--", linewidth=0.8)
            ax.text(0.05, 0.06, "Dashed: standard normal", transform=ax.transAxes, fontsize=6.5, color=GRAY)
        else:
            ax.set_ylim(0, None)
            ax.legend(loc="lower right")
        epoch_axis(ax, b)
    w.figure(
        "main",
        "posterior_geometry",
        fig,
        PROTOCOL
        + " Only variational stages have a posterior; autoencoder stages are left blank. Aggregate variance is Var(mu) + E[sigma squared], a marginal diagnostic that does not determine joint Gaussianity or sampleability; the dashed line is the standard-normal prior scale. "
        + lineage_note(b),
        data=b.tables["posterior_summary"],
    )


def main_diversity_compact(b: Bundle, w: Writer):
    fig, axes = plt.subplots(2, 1, figsize=(ONECOL, 3.6), sharex=True, sharey=True)
    fig.suptitle("Identifier diversity relative to the target", fontsize=9, fontweight="bold")
    records = []
    for i, subset in enumerate(b.subsets):
        ax = axes[i]
        for field, color, marker in [("passport", BLUE, "o"), ("card_expiry", INK, "s"), ("cvv", RED, "d")]:
            values = b.field_matrix("field_diversity", "effective_support", subset, fields=[field], relative=True)[0]
            ax.plot(b.x, values, color=color, marker=marker, markersize=3, label=pretty(field))
            records.extend(
                {"subset": subset, "field": field, "epoch": epoch, "effective_support_ratio": value}
                for epoch, value in zip(b.epochs, values)
            )
        ax.axhline(1, color=GRAY, linewidth=0.7, linestyle="--")
        ax.set_ylim(0, None)
        epoch_axis(ax, b)
        ax.set_ylabel("Support / target")
        panel(ax, "ab"[i], SUBSET_LABELS[subset])
        if i == 0:
            ax.set_xlabel("")
            ax.legend(loc="center left", fontsize=6, ncol=3)
    w.figure(
        "main",
        "diversity_compact",
        fig,
        "Single-column view of three contrasting identifier fields (passport, card expiry, CVV). The appendix includes all identifier fields. One is the target effective support; it is not a validity or full-distribution score. "
        + IDENTIFIER_NOTE
        + " "
        + lineage_note(b),
        data=pd.DataFrame(records),
    )


HEATMAPS = [
    # Appendix heatmaps: one figure per metric, both subsets, all checkpoints.
    # `target` appends the final-stage target column, `control` the shuffled-code
    # column, `ratio` divides by the target, `all_fields` uses the whole schema.
    dict(table="field_accuracy", metric="value_accuracy", name="field_token_accuracy", title="Value-token accuracy (%)", all_fields=True, control=True, fmt=".0f"),
    dict(table="field_format", metric="template_match_rate", name="global_format", title="Global template match (%)", target=True, fmt=".0f"),
    dict(table="field_format", metric="region_template_match_rate", name="regional_format", title="Region-conditional template match (%)", target=True, fmt=".0f"),
    dict(table="field_format", metric="relaxed_template_match_rate", name="relaxed_format", title="Relaxed template match (%)", target=True, fmt=".0f"),
    dict(table="field_format", metric="exact_value_match_rate", name="exact_value_recovery", title="Exact whole-value recovery (%)", target=True, fmt=".1f"),
    dict(table="field_diversity", metric="effective_support", name="effective_support", title="Effective support / target", ratio=True, fmt=".2f"),
    dict(table="field_format", metric="template_total_variation", name="template_distribution_tv", title="Template distribution TV", fmt=".2f"),
    dict(table="field_format", metric="template_unseen_mass", name="unseen_template_mass", title="Unseen template mass (%)", fmt=".0f"),
]  # fmt: skip


def field_heatmaps(b: Bundle, w: Writer):
    for spec in HEATMAPS:
        table, metric, name, title, fmt = (spec[key] for key in ("table", "metric", "name", "title", "fmt"))
        target_column, ratio, control = (spec.get(key, False) for key in ("target", "ratio", "control"))
        fields = b.fields if spec.get("all_fields") else b.identifiers
        fig, axes = figure(cols=2, height=max(4.5, len(fields) * 0.20 + 1), title=title)
        last = None
        for i, subset in enumerate(b.subsets):
            ax = axes[0, i]
            coverage = table == "field_format" and metric in (
                "template_match_rate",
                "region_template_match_rate",
                "relaxed_template_match_rate",
            )
            values = b.field_matrix(table, metric, subset, fields=fields, relative=ratio, coverage=coverage)
            column_labels = [str(e) for e in b.epochs]
            if target_column:
                targets = (
                    b.select(table, subset=subset, route="target", epoch=b.final)
                    .set_index("field")
                    .reindex(fields)[metric]
                    .to_numpy(float)
                )
                # Keep zero coverage explicitly in the target column.
                values = np.column_stack([values, targets])
                column_labels.append("Target")
            if control:
                values = np.column_stack(
                    [values, b.field_matrix(table, metric, subset, fields=fields, route=SHUFFLED)[:, -1]]
                )
                column_labels.append("Shuffle")
            scale = 1 if ratio or metric == "template_total_variation" else 100
            last = heatmap(
                ax,
                values * scale,
                [pretty(f) for f in fields],
                column_labels,
                vmax=1.6 if ratio else scale,
                fmt=fmt,
                cmap=SUPPORT_CMAP if ratio else None,
            )
            ax.set_xlabel("Cumulative epoch" + ("; final-stage control" if control else ""))
            panel(ax, "ab"[i], SUBSET_LABELS[subset])
        fig.colorbar(last, ax=list(axes.flat), location="bottom", shrink=0.65, fraction=0.04, pad=0.07, label=title)
        kind = "schema" if spec.get("all_fields") else "identifier"
        caption = f"{title} for all {len(fields)} {kind} fields and all {len(b.epochs)} posterior-mean checkpoints, with identical row order across subsets. "
        if target_column:
            caption += "Target is the cohort's own reference scored with the same metric. "
        if coverage:
            caption += "Gray dashes mean the inventory has zero target coverage, not model failure. "
        if ratio:
            caption += "One is matched effective support; values above one are over-dispersed by this metric. "
        if "template" in metric:
            caption += "Templates measure character-class shape; TV/unseen mass compare against the cohort's target template distribution, not the training inventory. "
        if ratio:
            caption += IDENTIFIER_NOTE + " "
        if control:
            caption += "Shuffle is the final checkpoint's mismatched-code control. "
        w.figure("appendix", name, fig, caption + ROUTE_NOTE, data=b.tables[table])


def serialization(b: Bundle, w: Writer):
    flags = b.select("validity", epoch=b.final, subset=b.subsets[0], route=MEAN).flag.tolist()
    fig, axes = figure(cols=2, height=4.75, title="Serialization flags along the lineage")
    for i, subset in enumerate(b.subsets):
        ax = axes[0, i]
        values = (
            b.select("validity", route=MEAN, subset=subset)
            .pivot(index="flag", columns="epoch", values="rate")
            .reindex(index=flags, columns=b.epochs)
            .to_numpy()
        )
        controls = (
            b.select("validity", route=SHUFFLED, subset=subset, epoch=b.final).set_index("flag").reindex(flags).rate
        )
        mesh = heatmap(
            ax,
            np.column_stack([values, controls]) * 100,
            [pretty(f) for f in flags],
            [*map(str, b.epochs), "Shuffle"],
            fmt=".0f",
        )
        panel(ax, "ab"[i], SUBSET_LABELS[subset])
        ax.set_xlabel("Cumulative epoch; final-stage control")
    fig.colorbar(mesh, ax=list(axes.flat), location="bottom", shrink=0.65, fraction=0.04, pad=0.07, label="Profiles (%)")
    w.figure(
        "appendix",
        "serialization",
        fig,
        PROTOCOL
        + f" All {len(flags)} serialization flags. A canonical parse is a successful serialization round trip, not recovery of the source values; the token round trip fails on non-canonical BPE segmentations of otherwise correct text. Complete-schema rates are structurally limited by sparse Mockaroo reference profiles and must not be compared as an unconditional quality score across subsets. "
        + ROUTE_NOTE,
        data=b.tables["validity"],
    )


def checksums(b: Bundle, w: Writer):
    # Luhn is the only arithmetic checksum the schema still carries: IBAN
    # mod-97 went with the iban field, so this is one row of panels, not two.
    fig, axes = figure(1, 2, height=2.6, title="Arithmetic checksum validity against chance")
    records = []
    for i, (field, chance, rule) in enumerate([("credit_card_number", 0.1, "Luhn")]):
        for j, subset in enumerate(b.subsets):
            ax = axes[i, j]
            plotted = [chance]
            for route, linestyle, marker in [(MEAN, "-", SUBSET_MARKERS[subset]), (SHUFFLED, "--", "x")]:
                rows = b.select("field_format", field=field, subset=subset, route=route).sort_values("epoch")
                y = rows.checksum_valid_rate.to_numpy(float)
                intervals = np.array(
                    [wilson(row.checksum_valid_rate, row.checksum_checked) for row in rows.itertuples()]
                )
                plotted += [*y, *intervals[np.isfinite(intervals)]]
                if route == MEAN:
                    ax.errorbar(
                        b.x,
                        y * 100,
                        yerr=np.stack([y - intervals[:, 0], intervals[:, 1] - y]) * 100,
                        color=SUBSET_COLORS[subset],
                        marker=marker,
                        linestyle=linestyle,
                        capsize=2,
                        label="Own code (95% Wilson)",
                    )
                else:
                    ax.plot(b.x, y * 100, linestyle=linestyle, marker=marker, color=GRAY, label="Shuffled control")
                for row, (low, high) in zip(rows.itertuples(), intervals):
                    records.append(
                        {
                            "subset": subset,
                            "epoch": row.epoch,
                            "field": field,
                            "route": route,
                            "rate": row.checksum_valid_rate,
                            "checked": row.checksum_checked,
                            "wilson_low": low,
                            "wilson_high": high,
                            "chance": chance,
                        }
                    )
            ax.axhline(chance * 100, color=RED, linestyle=":", label=f"Chance: {chance * 100:.2f}%")
            panel(ax, "abcd"[i * 2 + j], f"{rule} · {SUBSET_LABELS[subset]}")
            ax.set_ylabel("Valid / checkable values (%)")
            ax.set_ylim(max(0, 100 * min(plotted) - 1), 100 * max(plotted) + 1)
            epoch_axis(ax, b)
            ax.text(0.98, 0.06, "Target: 100% (off scale)", ha="right", transform=ax.transAxes, fontsize=6.3, color=GRAY)
            if i == 0 and j == 0:
                ax.legend(loc="lower left", fontsize=6)
    w.figure(
        "appendix",
        "checksum_controls",
        fig,
        "Checksum rates use each route's actual checkable-value denominator, not 10,000. Bars are descriptive 95% binomial Wilson intervals for the mean route; they are not across-run uncertainty or a paired significance test. Chance is 1/10 for Luhn; all checkable target values pass. Similar rates do not by themselves prove statistical independence of check digits and codes. "
        + ROUTE_NOTE,
        data=pd.DataFrame(records),
    )


def diversity_detail(b: Bundle, w: Writer):
    fig, axes = figure(2, 2, height=5.0, title="Distinct values alone can hide concentrated predictions")
    fields = b.identifiers
    for i, subset in enumerate(b.subsets):
        for j, (metric, title) in enumerate([("top1_share", "Largest value mode"), ("distinct_ratio", "Distinct / observed values")]):
            ax = axes[i, j]
            for route, offset, color, marker, label in [
                ("target", -0.18, GRAY, "|", "Target"),
                (MEAN, 0.18, SUBSET_COLORS[subset], SUBSET_MARKERS[subset], f"Epoch {b.final}"),
            ]:
                rows = b.select("field_diversity", subset=subset, epoch=b.final, route=route).set_index("field").reindex(fields)
                ax.scatter(rows[metric] * 100, np.arange(len(fields)) + offset, color=color, marker=marker, label=label, s=15)
            ax.set_yticks(range(len(fields)), [pretty(f) for f in fields])
            ax.invert_yaxis()
            ax.set_xlabel("Observed values (%)")
            if j == 0:
                ax.set_xscale("log")
            else:
                ax.set_xlim(-2, 103)
            ax.grid(axis="x")
            panel(ax, "abcd"[i * 2 + j], f"{SUBSET_LABELS[subset]} · {title}")
            if i == 0 and j == 1:
                ax.legend(loc="center left", fontsize=6)
    w.figure(
        "appendix",
        "mode_concentration",
        fig,
        "Final posterior-mean outputs versus the same cohort's target values. Top-1 share is the frequency of the most common whole value (log axis). Distinct ratio counts unique whole values relative to observed nonempty field values; sparse fields need not have 10,000 values. "
        + IDENTIFIER_NOTE,
        data=b.select("field_diversity", epoch=b.final),
    )


def posterior_detail(b: Bundle, w: Writer):
    if not b.variational_epochs:
        return
    manifest = b.manifest()
    slots, width, dim = manifest["latent_slots"], manifest["latent_width"], manifest["latent_dim"]
    fig, axes = figure(2, 2, height=4.6, title="Final-checkpoint posterior geometry per latent coordinate")
    for i, (metric, title, ylabel) in enumerate(
        [
            ("mu_variance", "Variation between profiles", "Var(mu)"),
            ("expected_sigma_squared", "Noise within a profile", "E[sigma squared]"),
            ("aggregate_variance", "Total marginal variance", "Var(mu) + E[sigma squared]"),
            ("coordinate_kl", "Coordinate information rate", "KL (nats)"),
        ]
    ):
        ax = axes.flat[i]
        for subset in b.subsets:
            rows = b.select("posterior_coordinates", subset=subset, epoch=b.final).sort_values("coordinate")
            ax.scatter(
                rows.coordinate,
                rows[metric],
                color=SUBSET_COLORS[subset],
                marker=SUBSET_MARKERS[subset],
                s=3.5,
                alpha=0.6,
                linewidths=0,
                rasterized=False,
                label=SUBSET_LABELS[subset],
            )
        for k in range(1, slots):
            ax.axvline(k * width - 0.5, color=GRAY, linewidth=0.4, linestyle=":")
        panel(ax, "abcd"[i], title)
        ax.set_xlabel(f"Latent coordinate ({slots} slots × {width})")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y")
        if i < 3:
            ax.set_yscale("log")
        if i == 2:
            ax.axhline(1, color=GRAY, linestyle="--", linewidth=0.8)
        if i == 0:
            ax.axhline(0.01, color=RED, linestyle=":", linewidth=0.8)
            ax.legend(loc="upper left", markerscale=2, fontsize=6)
    active = ", ".join(
        f"{SUBSET_LABELS[s]} {int(b.row('posterior_summary', subset=s, epoch=b.final).active_dimensions_variance_of_mu)}/{dim}"
        for s in b.subsets
    )
    w.figure(
        "appendix",
        "posterior_coordinates",
        fig,
        f"Epoch {b.final}; coordinate indices are preserved, not rank-sorted, and dotted vertical lines separate the encoder slots. Dashed line: standard-normal aggregate variance 1; dotted red line: active-coordinate threshold Var(mu) > 0.01. Active coordinates: {active}. Aggregate variance uses the law of total variance and does not establish joint Gaussianity.",
        data=b.select("posterior_coordinates", epoch=b.final),
    )


def profiles_and_draws(b: Bundle, w: Writer):
    marks = milestones(b)
    draws = [r for r in b.manifest()["routes"] if r.startswith("posterior_draw_")]
    fig, axes = figure(2 if draws else 1, 2, height=4.9 if draws else 2.8, title="Per-profile reconstruction and posterior-draw sensitivity")
    records = []
    for i, subset in enumerate(b.subsets):
        ax = axes[0, i]
        for epoch, (color, linestyle) in zip(marks, [(GRAY, ":"), (BLUE, "--"), (INK, "-")][-len(marks):]):
            rows = b.select("per_profile", subset=subset, epoch=epoch, route=MEAN)
            values = np.sort(rows.value_accuracy.to_numpy(float)) * 100
            ax.plot(values, np.arange(1, len(values) + 1) / len(values) * 100, color=color, linestyle=linestyle, label=f"Epoch {epoch}")
            records.extend(
                {"subset": subset, "epoch": epoch, "quantile": q, "value_accuracy": float(np.quantile(values / 100, q))}
                for q in [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]
            )
        panel(ax, "ab"[i], SUBSET_LABELS[subset] + " · profile distribution")
        ax.set_xlabel("Per-profile value-token accuracy (%)")
        ax.set_ylabel("Profiles at or below (%)")
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.grid()
        if i == 0:
            ax.legend(loc="upper left")
        if not draws:
            continue
        ax = axes[1, i]
        reference = series(b, "route_summary", "value_accuracy", subset, route=MEAN)
        for k, route in enumerate(draws):
            difference = (series(b, "route_summary", "value_accuracy", subset, route=route) - reference) * 100
            ax.plot(
                b.x,
                difference,
                color=COLORS[[0, 2, 3, 5][k % 4]],
                marker=["o", "d", "s", "^"][k % 4],
                linewidth=1,
                markersize=3,
                label=f"Draw {k}",
            )
        ax.axhline(0, color=GRAY, linewidth=0.7)
        panel(ax, "cd"[i], SUBSET_LABELS[subset] + " · draws minus mean")
        ax.set_ylabel("Value accuracy difference (pp)")
        epoch_axis(ax, b)
        if i == 0:
            ax.legend(loc="lower left", ncol=2, fontsize=6)
    caption = f"Top: empirical CDFs of per-profile value-token accuracy at epochs {', '.join(map(str, marks))}, weighting each profile equally; these are not the token-weighted route averages. "
    if draws:
        caption += "Bottom: every posterior draw minus the posterior-mean route at the variational stages (autoencoder stages have no draws); draws are decoding perturbations, not independent training seeds and not confidence intervals. "
    w.figure("appendix", "profile_distributions_and_draws", fig, caption + lineage_note(b), data=pd.DataFrame(records))

    fig, axes = figure(cols=2, height=2.8, title="Reconstruction quality as a function of profile length")
    records = []
    for i, subset in enumerate(b.subsets):
        ax = axes[0, i]
        final = b.select("per_profile", subset=subset, epoch=b.final, route=MEAN)
        edges = np.unique(np.quantile(final.length, np.linspace(0, 1, 9)))
        for epoch, color, marker in [(b.epochs[0], GRAY, "d"), (b.final, SUBSET_COLORS[subset], SUBSET_MARKERS[subset])]:
            rows = b.select("per_profile", subset=subset, epoch=epoch, route=MEAN).copy()
            rows["bin"] = pd.cut(rows.length, edges, include_lowest=True)
            grouped = rows.groupby("bin", observed=True).agg(
                length=("length", "mean"), accuracy=("value_accuracy", "mean"), profiles=("source_index", "size")
            )
            ax.plot(grouped.length, grouped.accuracy * 100, color=color, marker=marker, label=f"Epoch {epoch}")
            records.extend({"subset": subset, "epoch": epoch, "bin": str(key), **row.to_dict()} for key, row in grouped.iterrows())
        panel(ax, "ab"[i], SUBSET_LABELS[subset])
        ax.set_xlabel("Mean canvas length in bin (tokens)")
        ax.set_ylabel("Mean profile value accuracy (%)")
        ax.set_ylim(0, 100)
        ax.grid(axis="y")
        ax.legend(loc="lower left")
    w.figure(
        "appendix",
        "length_stratified_accuracy",
        fig,
        "Eight quantile bins of source canvas length per subset, with tied bin edges merged. Points are equal-profile means within each bin, not token-weighted global accuracies. The same held-out rows and bin edges are used for the initial and final checkpoints; counts and edges are in the companion CSV.",
        data=pd.DataFrame(records),
    )


def retrieval(b: Bundle, w: Writer):
    fig, axes = figure(cols=2, height=3.25, title="The correct code is identifiable within the retrieval cohort")
    matrices = []
    frames = []
    for subset in b.subsets:
        path = b.config["data_root"] / "vae" / b.stages[-1]["directory"] / subset / "metrics/retrieval_matrix.csv"
        frame = pd.read_csv(path, float_precision="round_trip")
        matrices.append(frame.filter(regex="^target_").to_numpy())
        frames.append(frame.assign(subset=subset))
    vmax = max(np.max(a) for a in matrices)
    for i, (subset, values) in enumerate(zip(b.subsets, matrices)):
        ax = axes[0, i]
        mesh = ax.imshow(values, cmap=HEATMAP_CMAP, vmin=0, vmax=vmax, interpolation="nearest")
        off_diagonal = np.where(np.eye(len(values), dtype=bool), np.inf, values)
        margins = np.min(off_diagonal, axis=1) - np.diag(values)
        correct = int((margins > 0).sum())
        panel(ax, "ab"[i], SUBSET_LABELS[subset] + f" · {correct}/{len(values)} correct")
        ax.set_xlabel("Target profile in cohort")
        ax.set_ylabel("Code donor in cohort")
        ax.set_xticks([0, 10, 20, len(values) - 1])
        ax.set_yticks([0, 10, 20, len(values) - 1])
        summary = b.row("retrieval", subset=subset, epoch=b.final)
        if (
            correct != round(summary.retrieval_accuracy * len(values))
            or not np.isclose(margins.min(), summary.minimum_margin)
            or not np.isclose(margins.mean(), summary.mean_margin)
        ):
            raise ValueError("Retrieval matrix contradicts the summary table")
    fig.colorbar(mesh, ax=list(axes.flat), location="bottom", shrink=0.65, fraction=0.05, label="Value cross-entropy (nats/token)")
    n = len(matrices[0])
    w.figure(
        "appendix",
        "retrieval_cross_loss",
        fig,
        f"Epoch {b.final}, actual {n}-by-{n} value cross-loss matrices from the manifest-bound retrieval Arrow artifacts, exported to CSV in plot_data. Colors share a common scale. A correct row has its diagonal as the unique minimum. This is a small equal-length conditioning probe, not a retrieval evaluation over the full 10,000 profiles.",
        data=pd.concat(frames),
    )


def stage_deltas(b: Bundle, w: Writer):
    fields = b.identifiers
    transitions = list(zip(b.epochs[:-1], b.epochs[1:]))
    fig, axes = figure(
        rows=len(b.subsets),
        cols=1,
        height=len(b.subsets) * (len(fields) * 0.2 + 1.3),
        title="Per-field change between consecutive checkpoints",
    )
    records, matrices, labels = [], [], []
    for subset in b.subsets:
        columns, labels = [], []
        for table, metric, short in DELTAS:
            matrix = b.field_matrix(table, metric, subset, coverage=metric == "template_match_rate")
            for j, (start, end) in enumerate(transitions):
                delta = 100 * (matrix[:, j + 1] - matrix[:, j])
                columns.append(delta)
                labels.append(f"{short}\n{start}→{end}")
                records.extend(
                    {
                        "subset": subset,
                        "field": field,
                        "metric": metric,
                        "from_epoch": start,
                        "to_epoch": end,
                        "delta_pp": None if not np.isfinite(value) else value,
                    }
                    for field, value in zip(fields, delta)
                )
        matrices.append(np.column_stack(columns))
    limit = max(1.0, float(np.ceil(np.nanmax(np.abs(np.concatenate([m.ravel() for m in matrices]))))))
    for i, (subset, values) in enumerate(zip(b.subsets, matrices)):
        values = np.where(np.abs(values) < 0.5, 0.0, values)  # no "-0" cells
        mesh = heatmap(axes[i, 0], values, [pretty(f) for f in fields], labels, vmin=-limit, vmax=limit, center=0, fmt="+.0f")
        panel(axes[i, 0], "ab"[i], SUBSET_LABELS[subset])
    fig.colorbar(mesh, ax=list(axes.flat), location="bottom", shrink=0.65, fraction=0.03, pad=0.04, label="Change (percentage points)")
    w.figure(
        "appendix",
        "stage_deltas",
        fig,
        f"All {len(fields)} identifier fields; each column is the change from one checkpoint to the next in value-token accuracy (Acc), global template match (Shape) and exact whole-value recovery (Exact). Blue/red are increases/decreases; gray marks unavailable target format coverage. Consecutive checkpoints differ in more than one factor (training data, objective, beta), so no column is a controlled ablation. "
        + lineage_note(b),
        data=pd.DataFrame(records),
    )


def templates(b: Bundle, w: Writer):
    columns = [("target", b.final, "Target"), *[(MEAN, epoch, f"Ep {epoch}") for epoch in milestones(b)]]
    for field in ("cvv", "card_expiry", "national_id", "tax_id"):
        fig, axes = figure(cols=2, height=2.85, title=f"{pretty(field)}: which character-class templates receive the mass?")
        records = []
        for i, subset in enumerate(b.subsets):
            data = b.select("field_format_templates", subset=subset, field=field)
            target = data.loc[data.route.eq("target") & data.epoch.eq(b.final)].sort_values("rank")
            final = data.loc[data.route.eq(MEAN) & data.epoch.eq(b.final)].sort_values("rank")
            selected = list(dict.fromkeys([*target.template.head(3), *final.template.head(3)]))
            left = np.zeros(len(columns))
            ax = axes[0, i]
            # Top-template CSVs are truncated. An unlisted selected template is
            # UNKNOWN, not zero; group all unlisted/unselected mass as remainder.
            for k, template in enumerate(selected):
                shares = []
                for route, epoch, label in columns:
                    match = data.loc[data.route.eq(route) & data.epoch.eq(epoch) & data.template.eq(template)]
                    share = float(match.share.iloc[0]) if len(match) else 0
                    shares.append(share * 100)
                    records.append(
                        {
                            "subset": subset,
                            "field": field,
                            "route": route,
                            "epoch": epoch,
                            "template": template,
                            "listed": bool(len(match)),
                            "listed_share": float(match.share.iloc[0]) if len(match) else np.nan,
                        }
                    )
                ax.barh(range(len(columns)), shares, left=left, height=0.65, color=COLORS[k], label=template, linewidth=0)
                left += shares
            ax.barh(range(len(columns)), np.maximum(0, 100 - left), left=left, height=0.65, color="#E5E7E9", label="Remainder", linewidth=0)
            ax.set_yticks(range(len(columns)), [c[2] for c in columns])
            ax.invert_yaxis()
            ax.set_xlim(0, 100)
            ax.set_xlabel("Listed template mass (%)")
            panel(ax, "ab"[i], SUBSET_LABELS[subset])
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), fontsize=5.5, ncol=2)
        w.figure(
            "appendix",
            f"templates_{field}",
            fig,
            f"{pretty(field)}: union of the three highest-ranked target and final predicted templates, displayed at epochs {', '.join(str(c[1]) for c in columns[1:])}. D/a/A denote digit/lowercase/uppercase runs. The source lists only the top 20 templates: only listed mass is drawn; an unlisted selected template remains in the gray remainder and is not asserted to have zero probability. Fields use their own observed-value denominators.",
            data=pd.DataFrame(records),
        )


def render(b: Bundle, w: Writer):
    main_reconstruction(b, w)
    main_identifiers(b, w)
    main_posterior(b, w)
    main_diversity_compact(b, w)
    field_heatmaps(b, w)
    serialization(b, w)
    checksums(b, w)
    diversity_detail(b, w)
    posterior_detail(b, w)
    profiles_and_draws(b, w)
    retrieval(b, w)
    stage_deltas(b, w)
    templates(b, w)
