"""Main-paper messages and comprehensive appendix views of the VAE lineage."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import MEAN, SHUFFLED, Bundle
from .export import Writer
from .style import (
    BLUE,
    COLORS,
    GOLD,
    GRAY,
    INK,
    ONECOL,
    RED,
    SEQUENTIAL,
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
STAGE_NOTE = "Gold shading marks continued training with format-verification loss after epoch 14; no matched continuation without that loss was evaluated."
IDENTIFIER_NOTE = "Diversity describes reconstructions across encoded held-out profiles, not unconditional samples; matching marginal support does not establish distributional equality or privacy."
POSTERIOR_NOTE = "Small conditional variance is posterior concentration, not classic posterior collapse to the prior: KL remains high and all 768 coordinates are active."


def series(b: Bundle, table: str, metric: str, subset: str, **filters):
    return (
        b.select(table, subset=subset, **filters)
        .set_index("epoch")
        .reindex(b.epochs)[metric]
        .to_numpy(float)
    )


def wilson(rate, count, z=1.959963984540054):
    """Binomial Wilson interval using the metric's actual checkable denominator."""
    if count <= 0 or not np.isfinite(rate):
        return np.nan, np.nan
    denominator = 1 + z * z / count
    center = (rate + z * z / (2 * count)) / denominator
    half = (
        z
        * np.sqrt(rate * (1 - rate) / count + z * z / (4 * count * count))
        / denominator
    )
    return (0 if rate == 0 else max(0, center - half)), (
        1 if rate == 1 else min(1, center + half)
    )


def main_reconstruction(b: Bundle, w: Writer):
    fig, axes = figure(
        cols=3,
        height=2.75,
        title="Training improves reconstruction; the decoder uses the profile code",
    )
    definitions = [
        ("Value-token accuracy", "route_summary", "value_accuracy", {"route": MEAN}),
        (
            "Canonical serialization",
            "validity",
            "rate",
            {"route": MEAN, "flag": "parse_valid"},
        ),
        ("Cross-loss retrieval", "retrieval", "mean_margin", {}),
    ]
    for i, (title, table, metric, filters) in enumerate(definitions):
        ax = axes[0, i]
        panel(ax, "abc"[i], title)
        for subset in b.subsets:
            scale = 1 if table == "retrieval" else 100
            subset_line(
                ax,
                b.epochs,
                scale * series(b, table, metric, subset, **filters),
                subset,
            )
            if i == 0:
                ax.plot(
                    b.epochs,
                    100 * series(b, table, metric, subset, route=SHUFFLED),
                    color=SUBSET_COLORS[subset],
                    linestyle="--",
                    linewidth=1,
                )
        epoch_axis(ax, b, percent=i < 2)
        ax.set_ylabel(
            "Accuracy (%)"
            if i == 0
            else "Profiles (%)"
            if i == 1
            else "Mean margin (nats/token)"
        )
        if i == 0:
            ax.legend(loc="upper left")
            ax.text(
                0.05,
                0.19,
                "Dashed: shuffled control",
                transform=ax.transAxes,
                fontsize=6.5,
                color=GRAY,
            )
        if i == 2:
            ax.text(
                0.04,
                0.06,
                "32/32 retrieval at every stage",
                transform=ax.transAxes,
                fontsize=6.3,
            )
            ax.set_ylim(0, 12)
    w.figure(
        "main",
        "reconstruction_and_latent_use",
        fig,
        PROTOCOL
        + " Dashed lines are mismatched-code controls. Canonical validity requires exact text/token round trips, not equality to the input profile. Retrieval is restricted to the 32-profile equal-length cohort; it does not establish exact identifier recovery. "
        + STAGE_NOTE,
        data=b.tables["route_summary"],
    )


def main_identifiers(b: Bundle, w: Writer):
    fields = sorted(
        b.identifiers,
        key=lambda f: (
            b.row(
                "field_diversity",
                subset=b.subsets[0],
                epoch=b.final,
                field=f,
                route=MEAN,
            ).effective_support
            / b.row(
                "field_diversity",
                subset=b.subsets[0],
                epoch=b.final,
                field=f,
                route="target",
            ).effective_support
        ),
    )
    fig, axes = figure(
        cols=3,
        height=4.85,
        title="Broad identifier support can coexist with weak exact recovery",
        sharey=True,
        gridspec_kw={"width_ratios": [1.2, 1.05, 1.05]},
    )
    specs = [
        ("Shape", "field_format", "template_match_rate", 100),
        ("Diversity", "field_diversity", "effective_support", 1),
        ("Exact recovery", "field_format", "exact_value_match_rate", 100),
    ]
    records = []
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
                    {
                        "subset": subset,
                        "field": field,
                        "metric": metric,
                        "plotted_value": value * scale,
                        "target": reference,
                    }
                )
        ax.set_yticks(y, [pretty(f) for f in fields])
        ax.grid(axis="both", linewidth=0.25)
        ax.set_ylim(len(fields) - 0.5, -0.8)
        ax.set_xlim((-0.04, 1.10) if i == 1 else (-3, 104))
        ax.set_xlabel(
            ["Template match (%)", "Support / target support", "Whole-value match (%)"][
                i
            ]
        )
        if i == 1:
            ax.axvline(1, color=GRAY, linestyle="--", linewidth=0.8)
            ax.set_xticks([0, 0.5, 1])
            ax.legend(
                loc="lower left",
                bbox_to_anchor=(0.03, 0.25),
                facecolor="white",
                frameon=True,
                edgecolor="none",
            )
        else:
            ax.set_xticks([0, 50, 100])
    w.figure(
        "main",
        "identifier_diversity_and_fidelity",
        fig,
        f"Epoch {b.final}, posterior mean; all 15 identifier fields. Short vertical marks in (a) are the target inventory coverage, and unavailable coverage is omitted (Mockaroo birth date and postcode). Effective support is exp(entropy); the line at one is the target ratio. Exact recovery is whole-string equality. "
        + IDENTIFIER_NOTE,
        data=pd.DataFrame(records),
    )


def main_format_stage(b: Bundle, w: Writer):
    epochs = [e for e in b.epochs if e >= 14]
    fig, axes = figure(
        cols=3, height=2.8, title="The format-loss stage brings mixed changes"
    )
    for i, (field, metric, title) in enumerate(
        [
            ("card_expiry", "exact_value_match_rate", "Expiry recovery rises"),
            ("iban", "template_match_rate", "IBAN shape gain recedes"),
            ("mac_address", "template_match_rate", "MAC shape deteriorates"),
        ]
    ):
        ax = axes[0, i]
        panel(ax, "abc"[i], title)
        for subset in b.subsets:
            rows = b.select(
                "field_format", subset=subset, field=field, route=MEAN
            ).set_index("epoch")
            subset_line(ax, epochs, rows.loc[epochs, metric] * 100, subset)
            target = b.row(
                "field_format",
                subset=subset,
                epoch=b.final,
                field=field,
                route="target",
            )[metric]
            if i > 0:
                ax.axhline(
                    target * 100,
                    color=SUBSET_COLORS[subset],
                    linestyle=":",
                    linewidth=0.8,
                )
        ax.set_xticks(epochs)
        ax.set_xlim(13.85, 16.15)
        ax.set_xlabel("Cumulative training epoch")
        ax.set_ylabel("Whole-value match (%)" if i == 0 else "Template match (%)")
        ax.set_ylim(0, 30) if i == 0 else ax.set_ylim(
            40, 103
        ) if i == 1 else ax.set_ylim(85, 101)
        ax.axvspan(14, 16.15, color=GOLD, alpha=0.20, zorder=0)
        ax.grid(axis="y")
        if i == 0:
            ax.legend(loc="upper left")
    w.figure(
        "main",
        "format_stage_tradeoffs",
        fig,
        "Epochs 14, 15 and 16: exact card-expiry recovery, global IBAN template match, and global MAC template match. Dotted lines are target format coverage; panels (b,c) use restricted vertical ranges. "
        + STAGE_NOTE
        + " These changes cannot be attributed to the auxiliary loss alone; expiry accuracy is a proxy, not a direct measurement of the expiry-month rule.",
        data=b.select("field_format", route=MEAN).loc[lambda d: d.epoch.ge(14)],
    )


def main_posterior(b: Bundle, w: Writer):
    fig, axes = figure(
        cols=3, height=2.8, title="Informative codes retain very little posterior noise"
    )
    for i, (metric, title, ylabel) in enumerate(
        [
            ("kl_per_profile_mean", "High information rate", "KL per profile (nats)"),
            ("posterior_std_mean", "Concentrated posterior", "Mean conditional std"),
            (
                "aggregate_variance_mean",
                "Prior scale mismatch",
                "Mean aggregate variance",
            ),
        ]
    ):
        ax = axes[0, i]
        panel(ax, "abc"[i], title)
        for subset in b.subsets:
            subset_line(
                ax, b.epochs, series(b, "posterior_summary", metric, subset), subset
            )
        epoch_axis(ax, b)
        ax.set_ylabel(ylabel)
        if i:
            ax.set_yscale("log")
            ax.axhline(1, color=GRAY, linestyle="--", linewidth=0.8)
            ax.text(
                0.05,
                0.87,
                "Standard normal: 1",
                transform=ax.transAxes,
                fontsize=6.5,
                color=GRAY,
            )
            ax.set_ylim((0.005, 1.7) if i == 1 else (0.02, 1.7))
        else:
            ax.set_ylim(0, 3800)
            ax.legend(loc="lower left")
    w.figure(
        "main",
        "posterior_concentration",
        fig,
        PROTOCOL
        + " Aggregate variance is Var(mu) + E[sigma squared], a marginal diagnostic; it does not determine joint Gaussianity or sampleability. "
        + POSTERIOR_NOTE
        + " The mismatch motivates evaluating a learned latent prior separately. "
        + STAGE_NOTE,
        data=b.tables["posterior_summary"],
    )


def main_diversity_compact(b: Bundle, w: Writer):
    fig, axes = plt.subplots(2, 1, figsize=(ONECOL, 3.6), sharex=True, sharey=True)
    fig.suptitle("Diversity improves selectively", fontsize=9, fontweight="bold")
    records = []
    for i, subset in enumerate(b.subsets):
        ax = axes[i]
        for field, color, marker in [
            ("passport", BLUE, "o"),
            ("card_expiry", INK, "s"),
            ("cvv", RED, "d"),
        ]:
            values = b.field_matrix(
                "field_diversity",
                "effective_support",
                subset,
                fields=[field],
                relative=True,
            )[0]
            ax.plot(
                b.epochs,
                values,
                color=color,
                marker=marker,
                markersize=3,
                label=pretty(field),
            )
            records.extend(
                {
                    "subset": subset,
                    "field": field,
                    "epoch": epoch,
                    "effective_support_ratio": value,
                }
                for epoch, value in zip(b.epochs, values)
            )
        ax.axhline(1, color=GRAY, linewidth=0.7, linestyle="--")
        epoch_axis(ax, b)
        ax.set_ylim(0, 1.75)
        ax.set_yticks([0, 0.5, 1, 1.5])
        ax.set_ylabel("Support / target")
        panel(ax, "ab"[i], SUBSET_LABELS[subset])
        if i == 0:
            ax.set_xlabel("")
            ax.legend(loc="upper left", fontsize=6, ncol=2)
    w.figure(
        "main",
        "diversity_compact",
        fig,
        "Single-column view of three contrasting field trajectories, selected to show recovery (passport), under/over-dispersion (card expiry), and persistent concentration (CVV). The appendix includes all 15 fields, including birth-date concentration. One is the target effective support; it is not a validity or full-distribution score. "
        + IDENTIFIER_NOTE
        + " "
        + STAGE_NOTE,
        data=pd.DataFrame(records),
    )


def field_heatmaps(b: Bundle, w: Writer):
    specs = [
        (
            "field_accuracy",
            "value_accuracy",
            "field_token_accuracy",
            "Value-token accuracy (%)",
            b.fields,
            False,
            False,
            True,
            ".0f",
        ),
        (
            "field_format",
            "template_match_rate",
            "global_format",
            "Global template match (%)",
            b.identifiers,
            True,
            False,
            False,
            ".0f",
        ),
        (
            "field_format",
            "region_template_match_rate",
            "regional_format",
            "Region-conditional template match (%)",
            b.identifiers,
            True,
            False,
            False,
            ".0f",
        ),
        (
            "field_format",
            "relaxed_template_match_rate",
            "relaxed_format",
            "Relaxed template match (%)",
            b.identifiers,
            True,
            False,
            False,
            ".0f",
        ),
        (
            "field_format",
            "exact_value_match_rate",
            "exact_value_recovery",
            "Exact whole-value recovery (%)",
            b.identifiers,
            True,
            False,
            False,
            ".1f",
        ),
        (
            "field_diversity",
            "effective_support",
            "effective_support",
            "Effective support / target",
            b.identifiers,
            False,
            True,
            False,
            ".2f",
        ),
        (
            "field_format",
            "template_total_variation",
            "template_distribution_tv",
            "Template distribution TV",
            b.identifiers,
            False,
            False,
            False,
            ".2f",
        ),
        (
            "field_format",
            "template_unseen_mass",
            "unseen_template_mass",
            "Unseen template mass (%)",
            b.identifiers,
            False,
            False,
            False,
            ".0f",
        ),
    ]
    for table, metric, name, title, fields, target_column, ratio, control, fmt in specs:
        fig, axes = figure(cols=2, height=max(4.5, len(fields) * 0.20 + 1), title=title)
        last = None
        for i, subset in enumerate(b.subsets):
            ax = axes[0, i]
            coverage = table == "field_format" and metric in (
                "template_match_rate",
                "region_template_match_rate",
                "relaxed_template_match_rate",
            )
            values = b.field_matrix(
                table, metric, subset, fields=fields, relative=ratio, coverage=coverage
            )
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
                    [
                        values,
                        b.field_matrix(
                            table, metric, subset, fields=fields, route=SHUFFLED
                        )[:, -1],
                    ]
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
            ax.set_xlabel(
                "Cumulative epoch" + ("; final-stage control" if control else "")
            )
            panel(ax, "ab"[i], SUBSET_LABELS[subset])
        fig.colorbar(
            last,
            ax=list(axes.flat),
            location="bottom",
            shrink=0.65,
            fraction=0.04,
            pad=0.07,
            label=title,
        )
        caption = f"{title} for all {'27 schema' if len(fields) == 27 else '15 identifier'} fields and all seven posterior-mean checkpoints, with identical row order across subsets. "
        if target_column:
            caption += (
                "Target is the cohort's own reference scored with the same metric. "
            )
        if coverage:
            caption += "Gray dashes mean the inventory has zero target coverage, not model failure. "
        if ratio:
            caption += "One is matched effective support; values above one are over-dispersed by this metric. "
        if "template" in metric:
            caption += "Templates measure character-class shape; TV/unseen mass compare against the cohort's target template distribution, not the training inventory. "
        if ratio:
            caption += IDENTIFIER_NOTE
        if control:
            caption += "Shuffle is the final checkpoint's mismatched-code control."
        w.figure("appendix", name, fig, caption, data=b.tables[table])


def serialization(b: Bundle, w: Writer):
    flags = b.select(
        "validity", epoch=b.final, subset=b.subsets[0], route=MEAN
    ).flag.tolist()
    fig, axes = figure(
        cols=2,
        height=4.75,
        title="Canonical round trips remain the serialization bottleneck",
    )
    for i, subset in enumerate(b.subsets):
        ax = axes[0, i]
        values = (
            b.select("validity", route=MEAN, subset=subset)
            .pivot(index="flag", columns="epoch", values="rate")
            .reindex(index=flags, columns=b.epochs)
            .to_numpy()
        )
        controls = (
            b.select("validity", route=SHUFFLED, subset=subset, epoch=b.final)
            .set_index("flag")
            .reindex(flags)
            .rate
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
    fig.colorbar(
        mesh,
        ax=list(axes.flat),
        location="bottom",
        shrink=0.65,
        fraction=0.04,
        pad=0.07,
        label="Profiles (%)",
    )
    w.figure(
        "appendix",
        "serialization",
        fig,
        PROTOCOL
        + " All 15 serialization flags. A canonical parse is a successful serialization round trip, not recovery of the source values. All-27-field completeness is structurally limited by sparse Mockaroo reference profiles and must not be compared as an unconditional quality score across subsets.",
        data=b.tables["validity"],
    )


def checksums(b: Bundle, w: Writer):
    fig, axes = figure(
        2, 2, height=4.9, title="Arithmetic checksum validity stays close to chance"
    )
    records = []
    for i, (field, chance, rule) in enumerate(
        [("credit_card_number", 0.1, "Luhn"), ("iban", 1 / 97, "IBAN mod-97")]
    ):
        for j, subset in enumerate(b.subsets):
            ax = axes[i, j]
            for route, linestyle, marker in [
                (MEAN, "-", SUBSET_MARKERS[subset]),
                (SHUFFLED, "--", "x"),
            ]:
                rows = b.select(
                    "field_format", field=field, subset=subset, route=route
                ).sort_values("epoch")
                y = rows.checksum_valid_rate.to_numpy(float)
                intervals = np.array(
                    [
                        wilson(row.checksum_valid_rate, row.checksum_checked)
                        for row in rows.itertuples()
                    ]
                )
                if route == MEAN:
                    ax.errorbar(
                        rows.epoch,
                        y * 100,
                        yerr=np.stack([y - intervals[:, 0], intervals[:, 1] - y]) * 100,
                        color=SUBSET_COLORS[subset],
                        marker=marker,
                        linestyle=linestyle,
                        capsize=2,
                        label="Own code (95% Wilson)",
                    )
                else:
                    ax.plot(
                        rows.epoch,
                        y * 100,
                        linestyle=linestyle,
                        marker=marker,
                        color=GRAY,
                        label="Shuffled control",
                    )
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
            ax.axhline(
                chance * 100,
                color=RED,
                linestyle=":",
                label=f"Chance: {chance * 100:.2f}%",
            )
            panel(ax, "abcd"[i * 2 + j], f"{rule} · {SUBSET_LABELS[subset]}")
            ax.set_ylabel("Valid / checkable values (%)")
            epoch_axis(ax, b)
            ax.set_ylim((7, 13.5) if i == 0 else (0, 4.8))
            ax.text(
                0.98,
                0.94,
                "Target: 100% (off scale)",
                ha="right",
                transform=ax.transAxes,
                fontsize=6.3,
                color=GRAY,
            )
            if i == 0 and j == 0:
                ax.legend(loc="lower left", fontsize=6)
            if i == 1:
                ax.text(
                    0.03,
                    0.79,
                    f"Chance: {100 / 97:.2f}%",
                    transform=ax.transAxes,
                    color=RED,
                    fontsize=6.5,
                )
    w.figure(
        "appendix",
        "checksum_controls",
        fig,
        "Checksum rates use each route's actual checkable-value denominator, not 10,000. Bars are descriptive 95% binomial Wilson intervals for the mean route; they are not across-run uncertainty or a paired significance test. Chance is 1/10 for Luhn and 1/97 for IBAN; all checkable target values pass. Similar rates do not by themselves prove statistical independence of check digits and codes. "
        + STAGE_NOTE,
        data=pd.DataFrame(records),
    )


def diversity_detail(b: Bundle, w: Writer):
    fig, axes = figure(
        2,
        2,
        height=5.0,
        title="Distinct values alone can hide concentrated predictions",
    )
    fields = b.identifiers
    for i, subset in enumerate(b.subsets):
        for j, (metric, title) in enumerate(
            [
                ("top1_share", "Largest value mode"),
                ("distinct_ratio", "Distinct / observed values"),
            ]
        ):
            ax = axes[i, j]
            for route, offset, color, marker, label in [
                ("target", -0.18, GRAY, "|", "Target"),
                (MEAN, 0.18, SUBSET_COLORS[subset], SUBSET_MARKERS[subset], "Epoch 16"),
            ]:
                rows = (
                    b.select(
                        "field_diversity", subset=subset, epoch=b.final, route=route
                    )
                    .set_index("field")
                    .reindex(fields)
                )
                ax.scatter(
                    rows[metric] * 100,
                    np.arange(len(fields)) + offset,
                    color=color,
                    marker=marker,
                    label=label,
                    s=15,
                )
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
    fig, axes = figure(
        2,
        2,
        height=4.6,
        title="The final posterior varies across every latent coordinate",
    )
    for i, (metric, title, ylabel) in enumerate(
        [
            ("mu_variance", "Variation between profiles", "Var(mu)"),
            ("expected_sigma_squared", "Noise within a profile", "E[sigma squared]"),
            (
                "aggregate_variance",
                "Total marginal variance",
                "Var(mu) + E[sigma squared]",
            ),
            ("coordinate_kl", "Coordinate information rate", "KL (nats)"),
        ]
    ):
        ax = axes.flat[i]
        for subset in b.subsets:
            rows = b.select(
                "posterior_coordinates", subset=subset, epoch=b.final
            ).sort_values("coordinate")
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
        panel(ax, "abcd"[i], title)
        ax.set_xlabel("Latent coordinate (1 slot × 768)")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y")
        if i < 3:
            ax.set_yscale("log")
        if i == 2:
            ax.axhline(1, color=GRAY, linestyle="--", linewidth=0.8)
        if i == 0:
            ax.axhline(0.01, color=RED, linestyle=":", linewidth=0.8)
            ax.legend(loc="upper left", markerscale=2, fontsize=6)
    w.figure(
        "appendix",
        "posterior_coordinates",
        fig,
        "Epoch 16; the coordinate indices are preserved, not independently rank-sorted. Dashed line: standard-normal aggregate variance 1; dotted line: active-coordinate threshold Var(mu) > 0.01. Both subsets have 768/768 active coordinates. "
        + POSTERIOR_NOTE,
        data=b.select("posterior_coordinates", epoch=b.final),
    )


def profiles_and_draws(b: Bundle, w: Writer):
    fig, axes = figure(
        2,
        2,
        height=4.9,
        title="Reconstruction gains span profiles; posterior draws change little",
    )
    records = []
    for i, subset in enumerate(b.subsets):
        ax = axes[0, i]
        for epoch, color, linestyle in [
            (b.epochs[0], GRAY, ":"),
            (14, BLUE, "--"),
            (b.final, INK, "-"),
        ]:
            rows = b.select("per_profile", subset=subset, epoch=epoch, route=MEAN)
            values = np.sort(rows.value_accuracy.to_numpy(float)) * 100
            ax.plot(
                values,
                np.arange(1, len(values) + 1) / len(values) * 100,
                color=color,
                linestyle=linestyle,
                label=f"Epoch {epoch}",
            )
            for q in [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]:
                records.append(
                    {
                        "subset": subset,
                        "epoch": epoch,
                        "quantile": q,
                        "value_accuracy": float(np.quantile(values / 100, q)),
                    }
                )
        panel(ax, "ab"[i], SUBSET_LABELS[subset] + " · profile distribution")
        ax.set_xlabel("Per-profile value-token accuracy (%)")
        ax.set_ylabel("Profiles at or below (%)")
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.grid()
        if i == 0:
            ax.legend(loc="upper left")
        ax = axes[1, i]
        reference = series(b, "route_summary", "value_accuracy", subset, route=MEAN)
        for k in range(4):
            difference = (
                series(
                    b,
                    "route_summary",
                    "value_accuracy",
                    subset,
                    route=f"posterior_draw_{k}",
                )
                - reference
            ) * 100
            ax.plot(
                b.epochs,
                difference,
                color=COLORS[[0, 2, 3, 5][k]],
                marker=["o", "d", "s", "^"][k],
                linewidth=1,
                markersize=3,
                label=f"Draw {k}",
            )
        ax.axhline(0, color=GRAY, linewidth=0.7)
        panel(ax, "cd"[i], SUBSET_LABELS[subset] + " · draws minus mean")
        ax.set_ylabel("Value accuracy difference (pp)")
        epoch_axis(ax, b)
        if i == 0:
            ax.legend(loc="lower right", ncol=2, fontsize=6)
    w.figure(
        "appendix",
        "profile_distributions_and_draws",
        fig,
        "Top: empirical CDFs of per-profile value-token accuracy, weighting each profile equally; these are not the token-weighted route averages. Bottom: all four posterior draws minus the posterior-mean route; draws are decoding perturbations, not independent training seeds and not confidence intervals. "
        + STAGE_NOTE,
        data=pd.DataFrame(records),
    )

    fig, axes = figure(
        cols=2,
        height=2.8,
        title="Reconstruction quality as a function of profile length",
    )
    records = []
    for i, subset in enumerate(b.subsets):
        ax = axes[0, i]
        final = b.select("per_profile", subset=subset, epoch=b.final, route=MEAN)
        edges = np.unique(np.quantile(final.length, np.linspace(0, 1, 9)))
        for epoch, color, marker in [
            (b.epochs[0], GRAY, "d"),
            (b.final, SUBSET_COLORS[subset], SUBSET_MARKERS[subset]),
        ]:
            rows = b.select(
                "per_profile", subset=subset, epoch=epoch, route=MEAN
            ).copy()
            rows["bin"] = pd.cut(rows.length, edges, include_lowest=True)
            grouped = rows.groupby("bin", observed=True).agg(
                length=("length", "mean"),
                accuracy=("value_accuracy", "mean"),
                profiles=("source_index", "size"),
            )
            ax.plot(
                grouped.length,
                grouped.accuracy * 100,
                color=color,
                marker=marker,
                label=f"Epoch {epoch}",
            )
            records.extend(
                {"subset": subset, "epoch": epoch, "bin": str(key), **row.to_dict()}
                for key, row in grouped.iterrows()
            )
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
    fig, axes = figure(
        cols=2,
        height=3.25,
        title="The correct code is identifiable within the retrieval cohort",
    )
    matrices = []
    frames = []
    for subset in b.subsets:
        path = (
            b.config["data_root"]
            / "vae"
            / b.stages[-1]["directory"]
            / subset
            / "metrics/retrieval_matrix.csv"
        )
        frame = pd.read_csv(path, float_precision="round_trip")
        matrices.append(frame.filter(regex="^target_").to_numpy())
        frames.append(frame.assign(subset=subset))
    vmax = max(np.max(a) for a in matrices)
    for i, (subset, values) in enumerate(zip(b.subsets, matrices)):
        ax = axes[0, i]
        mesh = ax.imshow(
            values, cmap=SEQUENTIAL, vmin=0, vmax=vmax, interpolation="nearest"
        )
        panel(
            ax,
            "ab"[i],
            SUBSET_LABELS[subset] + f" · {len(values)}/{len(values)} correct",
        )
        ax.set_xlabel("Target profile in cohort")
        ax.set_ylabel("Code donor in cohort")
        ax.set_xticks([0, 10, 20, 31])
        ax.set_yticks([0, 10, 20, 31])
        off_diagonal = np.where(np.eye(len(values), dtype=bool), np.inf, values)
        margins = np.min(off_diagonal, axis=1) - np.diag(values)
        summary = b.row("retrieval", subset=subset, epoch=b.final)
        if (
            not (margins > 0).all()
            or not np.isclose(margins.min(), summary.minimum_margin)
            or not np.isclose(margins.mean(), summary.mean_margin)
        ):
            raise ValueError("Retrieval matrix contradicts the strict-diagonal result")
    fig.colorbar(
        mesh,
        ax=list(axes.flat),
        location="bottom",
        shrink=0.65,
        fraction=0.05,
        label="Value cross-entropy (nats/token)",
    )
    w.figure(
        "appendix",
        "retrieval_cross_loss",
        fig,
        "Epoch 16, actual 32-by-32 value cross-loss matrices from the manifest-bound retrieval Arrow artifacts, exported to CSV in plot_data. Colors share a common scale. Every diagonal is the unique row minimum. This is a small equal-length conditioning probe, not a retrieval evaluation over the full 10,000 profiles.",
        data=pd.concat(frames),
    )


def stage_deltas(b: Bundle, w: Writer):
    fields = b.identifiers
    fig, axes = figure(
        cols=2,
        height=4.7,
        title="Every identifier's change during the format-loss stage",
    )
    records = []
    for i, subset in enumerate(b.subsets):
        columns = []
        for table, metric in [
            ("field_accuracy", "value_accuracy"),
            ("field_format", "template_match_rate"),
            ("field_format", "exact_value_match_rate"),
        ]:
            matrix = b.field_matrix(
                table, metric, subset, coverage=metric == "template_match_rate"
            )
            for final in (15, 16):
                delta = 100 * (
                    matrix[:, b.epochs.index(final)] - matrix[:, b.epochs.index(14)]
                )
                columns.append(delta)
                records.extend(
                    {
                        "subset": subset,
                        "field": field,
                        "metric": metric,
                        "from_epoch": 14,
                        "to_epoch": final,
                        "delta_pp": None if not np.isfinite(value) else value,
                    }
                    for field, value in zip(fields, delta)
                )
        values = np.column_stack(columns)
        mesh = heatmap(
            axes[0, i],
            values,
            [pretty(f) for f in fields],
            [
                "Acc\n+1ep",
                "Acc\n+2ep",
                "Shape\n+1ep",
                "Shape\n+2ep",
                "Exact\n+1ep",
                "Exact\n+2ep",
            ],
            vmin=-21,
            vmax=21,
            center=0,
            fmt="+.1f",
        )
        panel(axes[0, i], "ab"[i], SUBSET_LABELS[subset])
    fig.colorbar(
        mesh,
        ax=list(axes.flat),
        location="bottom",
        shrink=0.65,
        fraction=0.05,
        label="Change from epoch 14 (percentage points)",
    )
    w.figure(
        "appendix",
        "format_stage_all_fields",
        fig,
        "All 15 identifier fields, changes from epoch 14 to epochs 15 and 16 in value-token accuracy, global template match, and exact whole-value recovery. Blue/red indicate increases/decreases; gray denotes unavailable target format coverage. Additional training is confounded with enabling the format loss; this is a stage comparison, not a causal ablation.",
        data=pd.DataFrame(records),
    )


def templates(b: Bundle, w: Writer):
    for field in ("cvv", "card_expiry", "iban", "mac_address"):
        fig, axes = figure(
            cols=2,
            height=2.85,
            title=f"{pretty(field)}: which character-class templates receive the mass?",
        )
        records = []
        for i, subset in enumerate(b.subsets):
            data = b.select("field_format_templates", subset=subset, field=field)
            target = data.loc[
                data.route.eq("target") & data.epoch.eq(b.final)
            ].sort_values("rank")
            final = data.loc[data.route.eq(MEAN) & data.epoch.eq(b.final)].sort_values(
                "rank"
            )
            selected = list(
                dict.fromkeys([*target.template.head(3), *final.template.head(3)])
            )
            columns = [
                ("target", b.final, "Target"),
                (MEAN, b.epochs[0], f"Ep {b.epochs[0]}"),
                (MEAN, 14, "Ep 14"),
                (MEAN, b.final, "Ep 16"),
            ]
            left = np.zeros(len(columns))
            ax = axes[0, i]
            # Top-template CSVs are truncated. An unlisted selected template is
            # UNKNOWN, not zero; group all unlisted/unselected mass as remainder.
            for k, template in enumerate(selected):
                shares = []
                for route, epoch, label in columns:
                    match = data.loc[
                        data.route.eq(route)
                        & data.epoch.eq(epoch)
                        & data.template.eq(template)
                    ]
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
                            "listed_share": float(match.share.iloc[0])
                            if len(match)
                            else np.nan,
                        }
                    )
                ax.barh(
                    range(len(columns)),
                    shares,
                    left=left,
                    height=0.65,
                    color=COLORS[k],
                    label=template,
                    linewidth=0,
                )
                left += shares
            ax.barh(
                range(len(columns)),
                np.maximum(0, 100 - left),
                left=left,
                height=0.65,
                color="#E5E7E9",
                label="Remainder",
                linewidth=0,
            )
            ax.set_yticks(range(len(columns)), [c[2] for c in columns])
            ax.invert_yaxis()
            ax.set_xlim(0, 100)
            ax.set_xlabel("Listed template mass (%)")
            panel(ax, "ab"[i], SUBSET_LABELS[subset])
            ax.legend(
                loc="upper center", bbox_to_anchor=(0.5, -0.27), fontsize=5.5, ncol=2
            )
        w.figure(
            "appendix",
            f"templates_{field}",
            fig,
            f"{pretty(field)}: union of the three highest-ranked target and final predicted templates, displayed at the initial, epoch-14 and final stages. D/a/A denote digit/lowercase/uppercase runs. The source lists only the top 20 templates: only listed mass is drawn; an unlisted selected template remains in the gray remainder and is not asserted to have zero probability. Fields use their own observed-value denominators.",
            data=pd.DataFrame(records),
        )


def render(b: Bundle, w: Writer):
    main_reconstruction(b, w)
    main_identifiers(b, w)
    main_format_stage(b, w)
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
