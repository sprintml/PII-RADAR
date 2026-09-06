"""Clearly marked historical PoC mockups, backed by real DDIM/ReGen metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from .data import Bundle
from .export import Writer, number
from .style import BLUE, GRAY, INK, RED, figure, heatmap, panel, pretty

DM_SCOPE = "Historical PoC/layout mockup: vae_profile_ddim_10ep uses an earlier 20-field Privasis VAE, not any checkpoint in the 27-field 10M lineage. Sampling is conditioned on held-out field lengths and total canvas length; this is not unconditional generation."
REGEN_SCOPE = "Historical PoC/layout mockup: the one-epoch Privasis editor uses a deterministic ModernBERT code, not the current VAE/DM stack. Its 22,646 seed-42 pairs reuse training templates and the profile population; only pairings are rematched."


def render_dm(b: Bundle, w: Writer):
    d = b.dm
    g = d["generation"]
    fig, axes = figure(
        cols=2,
        height=3.4,
        title="Historical DDIM PoC · decoded structure remains the bottleneck",
        gridspec_kw={"width_ratios": [1.05, 1]},
    )
    items = [
        ("Unique texts", g["diversity"]["uniqueness_rate"]),
        ("Terminal EOS", g["validity"]["eos_valid"]["rate"]),
        ("Schema valid", g["validity"]["schema_valid"]["rate"]),
        (
            "Requested layout",
            d["conditioning_adherence"]["exact_ordered_layout_match_rate"],
        ),
        ("Canonical parse", g["validity"]["parse_valid"]["rate"]),
    ]
    ax = axes[0, 0]
    for i, (label, value) in enumerate(items):
        ax.barh(i, value * 100, color=RED if i == 4 else BLUE, height=0.58, linewidth=0)
        ax.text(value * 100 + 2, i, f"{value * 100:.2f}", va="center", fontsize=7)
    ax.set_yticks(range(len(items)), [i[0] for i in items])
    ax.invert_yaxis()
    ax.set_xlim(0, 122)
    ax.set_xticks([0, 50, 100])
    ax.set_xlabel("Generated profiles (%)")
    ax.grid(axis="x")
    panel(ax, "a", "Diversity does not imply validity")
    pairs = [
        "citizenship|native_language",
        "citizenship|ethnicity",
        "citizenship|id_type",
    ]
    ax = axes[0, 1]
    for i, pair in enumerate(pairs):
        r = g["dependencies"][pair]
        actual = r["normalized_mutual_information"]
        target = r["reference"]["normalized_mutual_information"]
        ax.plot([actual, target], [i, i], color=GRAY, linewidth=1)
        ax.scatter(
            actual, i, color=BLUE, s=24, marker="o", label="DDIM" if i == 0 else None
        )
        ax.scatter(
            target,
            i,
            color=INK,
            s=24,
            marker="|",
            label="Reference" if i == 0 else None,
        )
    ax.set_yticks(
        range(len(pairs)),
        [
            "Citizenship /\nlanguage",
            "Citizenship /\nethnicity",
            "Citizenship /\nID type",
        ],
    )
    ax.set_ylim(2.7, -0.5)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Normalized mutual information")
    ax.legend(loc="lower left", fontsize=6.5)
    ax.grid(axis="x")
    panel(ax, "b", "Dependencies weaken")
    w.figure(
        "mockups",
        "sampling_quality",
        fig,
        DM_SCOPE
        + " 10,000 generated profiles, 50 deterministic DDIM steps. Quality bars are separate diagnostics, not a cumulative funnel. Dependency scores compare generated and held-out reference marginals. High uniqueness does not establish novelty against training data; the collision index was not evaluated.",
        data=pd.DataFrame(items, columns=["metric", "rate"]),
    )

    fields = list(g["fields"])
    fig, axes = figure(
        cols=2,
        height=5.9,
        title="Historical DDIM PoC · field presence and conditional validity",
        gridspec_kw={"width_ratios": [1, 1.1]},
    )
    values = np.array(
        [
            [
                g["fields"][f][key] * 100
                for key in ["presence_rate", "format_valid_rate", "range_valid_rate"]
            ]
            for f in fields
        ]
    )
    mesh = heatmap(
        axes[0, 0],
        values,
        [pretty(f) for f in fields],
        ["Present", "Format", "Range"],
        fmt=".1f",
    )
    panel(axes[0, 0], "a", "Different denominators")
    ax = axes[0, 1]
    for i, field in enumerate(fields):
        actual = g["schema"]["generated_key_presence_rates"][field]
        reference = g["schema"]["reference_key_presence_rates"].get(field, 0)
        ax.plot([reference * 100, actual * 100], [i, i], color=GRAY, linewidth=0.8)
        ax.scatter(actual * 100, i, color=BLUE, marker="o", s=14)
        ax.scatter(reference * 100, i, color=INK, marker="|", s=18)
    ax.set_yticks(range(len(fields)), [pretty(f) for f in fields])
    ax.set_ylim(len(fields) - 0.5, -0.5)
    ax.set_xlim(-3, 103)
    ax.grid(axis="x")
    ax.set_xlabel("Profiles with key (%)")
    panel(ax, "b", "Dots: generated; ticks: reference")
    fig.colorbar(
        mesh,
        ax=list(axes.flat),
        location="bottom",
        fraction=0.035,
        pad=0.04,
        shrink=0.6,
        label="Rate (%)",
    )
    rows = []
    for f in fields:
        r = g["fields"][f]
        distribution = r.get(
            "categorical_distribution",
            r.get("numeric_distribution", r.get("string_distribution", {})).get(
                "exact_value_distance", {}
            ),
        )
        rows.append(
            {
                "field": f,
                "presence": r["presence"],
                "presence_rate": r["presence_rate"],
                "format_valid_rate": r["format_valid_rate"],
                "range_valid_rate": r["range_valid_rate"],
                "unique_values": r["unique_values"],
                "total_variation": distribution.get("total_variation"),
            }
        )
    w.figure(
        "mockups",
        "field_diagnostics",
        fig,
        DM_SCOPE
        + " Presence uses all 10,000 profiles. Format and range are conditional on a field being present, and use the historical evaluator's definitions. Numeric rates are not interchangeable with the 10M lineage's mined-template checks.",
        data=pd.DataFrame(rows),
    )

    r = d["representations"]
    w.table(
        "main",
        "latent_fit",
        ["Metric", "Reference", "DDIM", "Error"],
        [
            [
                "Mean coordinate mean",
                number(r["reference_coordinate_mean"], 6),
                number(r["generated_coordinate_mean"], 6),
                number(r["normalized_mean_drift"], 6) + " (normalized drift)",
            ],
            [
                "Mean coordinate std",
                number(r["reference_coordinate_std"], 6),
                number(r["generated_coordinate_std"], 6),
                number(r["diagonal_std_error"], 6) + " (diagonal error)",
            ],
            [
                "128-projection sliced Wasserstein",
                "—",
                "—",
                number(r["sliced_wasserstein_128"], 6),
            ],
            ["Finite samples", "—", f"{r['samples']}/{r['samples']}", "—"],
        ],
        DM_SCOPE
        + " 768 dimensions. Marginal latent fit is not a test of joint or layout-conditional fit, nor decoded usability.",
        align="lrrl",
    )
    rows_validity = [
        [pretty(key), value["count"], number(value["rate"], 6)]
        for key, value in g["validity"].items()
    ]
    rows_validity.append(
        [
            "Exact requested layout",
            d["conditioning_adherence"]["exact_ordered_layout_match_count"],
            number(d["conditioning_adherence"]["exact_ordered_layout_match_rate"], 6),
        ]
    )
    w.table(
        "appendix",
        "decoded_quality",
        ["Diagnostic", "Count", "Rate"],
        rows_validity,
        DM_SCOPE
        + " All recorded structural diagnostics; fractions over 10,000 samples. Complete 20-field schema is secondary because date and date-of-birth are generally alternative fields.",
    )
    w.table(
        "appendix",
        "field_diagnostics",
        ["Field", "Present N", "Presence", "Format", "Range", "Unique", "Value TV"],
        [
            [
                pretty(r["field"]),
                r["presence"],
                number(r["presence_rate"]),
                number(r["format_valid_rate"]),
                number(r["range_valid_rate"]),
                r["unique_values"],
                number(r["total_variation"]),
            ]
            for r in rows
        ],
        DM_SCOPE
        + " Rates are fractions. Value TV is only populated where provided; near-one TV is expected for largely unique strings and is not by itself a failure of generation.",
    )
    dependency_rows = []
    for pair, r in g["dependencies"].items():
        dependency_rows.append(
            [
                pair.replace("_", " ").replace("|", " / "),
                r["count"],
                number(r["coverage_rate"]),
                number(r["normalized_mutual_information"]),
                number(r["reference"]["normalized_mutual_information"]),
                number(r["joint_distance"]["total_variation"]),
            ]
        )
    w.table(
        "appendix",
        "dependencies",
        ["Field pair", "N", "Coverage", "Gen. NMI", "Ref. NMI", "Joint TV"],
        dependency_rows,
        DM_SCOPE
        + " All measured dependency pairs. Joint comparisons use available paired fields and the matching historical reference cohort.",
    )
    w.table(
        "appendix",
        "future_sampling_protocol",
        ["Evaluation axis", "Required observation", "Current 10M-stack evidence"],
        [
            [
                "Conditioning",
                "Report requested and independently sampled layouts separately",
                "Not evaluated",
            ],
            [
                "Decoded usability",
                "Canonical parse, field coverage, exact layout",
                "Not evaluated",
            ],
            [
                "Marginal diversity",
                "Support, modes, templates beside training/held-out targets",
                "Not evaluated",
            ],
            [
                "Joint coherence",
                "Region/phone, name/email, date/age dependencies",
                "Not evaluated",
            ],
            [
                "Identifier semantics",
                "Luhn, IBAN and grammar validity with checkable N",
                "Not evaluated",
            ],
            [
                "Novelty and leakage",
                "Training collisions and explicit privacy evaluation",
                "Not evaluated",
            ],
            [
                "Controls",
                "Matched source VAE codes, Gaussian prior, learned prior",
                "Not evaluated",
            ],
        ],
        "Protocol mockup for a DM fitted to the new 10M lineage. These are prospective measurements, not synthetic numeric results. The historical PoC uses a different source VAE.",
        align=r"p{1.15in}p{3.15in}p{1.7in}",
    )


CONTROL_LABELS = {
    "correct_target": "Correct target",
    "shuffled_target_same_layout": "Shuffled, same layout",
    "zero_code": "Zero code",
    "mean_code": "Mean code",
    "source_profile": "Source profile",
}


def render_regen(b: Bundle, w: Writer):
    d = b.regen
    metrics = d["metrics"]
    correct = metrics["correct_target"]
    fig, axes = figure(
        cols=2,
        height=3.3,
        title="Historical ReGen PoC · a strong edit gate can hide weak replacement",
    )
    ax = axes[0, 0]
    items = [
        ("Edit\nrecall", "tpr"),
        ("Copy\nspecificity", "tnr"),
        ("Story\naccuracy", "story_token_accuracy"),
        ("Replacement\naccuracy", "replacement_accuracy"),
    ]
    values = [100 * correct[key] for _, key in items]
    ax.bar(range(4), values, width=0.62, color=[BLUE, BLUE, GRAY, RED], linewidth=0)
    for i, value in enumerate(values):
        ax.text(i, value + 2, f"{value:.2f}", ha="center", fontsize=7)
    ax.set_xticks(range(4), [name for name, _ in items])
    ax.set_ylim(0, 114)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Rate (%)")
    ax.grid(axis="y")
    panel(ax, "a", "Report replacement separately")
    ax = axes[0, 1]
    for i, (key, label) in enumerate(CONTROL_LABELS.items()):
        value = metrics[key]["replacement_accuracy"] * 100
        ax.scatter(
            value,
            i,
            color=RED if key == "correct_target" else INK,
            marker="o" if key == "correct_target" else "s",
            s=24,
        )
        ax.text(value + 0.012, i, f"{value:.4f}", va="center", fontsize=6.5)
    ax.set_yticks(range(5), list(CONTROL_LABELS.values()))
    ax.set_ylim(4.7, -0.5)
    ax.set_xlim(21.10, 21.40)
    ax.set_xticks([21.1, 21.2, 21.3, 21.4])
    ax.set_xlabel("Replacement accuracy (%) · zoomed axis")
    ax.grid(axis="x")
    panel(ax, "b", "Changing the code barely matters")
    w.figure(
        "mockups",
        "gate_and_replacement",
        fig,
        REGEN_SCOPE
        + " Edit recall, copy specificity, story accuracy and replacement accuracy have different denominators. Panel (b) deliberately expands 21.10–21.40% to show the controls. Exact stories are 0/22,646 for every control. The same-layout shuffled control reproduces the near-null conditioning effect.",
        data=pd.DataFrame(metrics).T.rename_axis("control").reset_index(),
    )

    fig, axes = figure(
        cols=2,
        height=2.8,
        title="Historical ReGen PoC · the paired conditioning advantage includes zero",
    )
    ax = axes[0, 0]
    point = d["sensitivity"]["correct_minus_shuffled_percentage_points"]
    low, high = (
        np.asarray(d["paired_comparison"]["replacement_accuracy_margin_95ci"]) * 100
    )
    ax.errorbar(
        point,
        0,
        xerr=[[point - low], [high - point]],
        fmt="o",
        color=RED,
        capsize=5,
        markersize=5,
    )
    ax.axvline(0, color=GRAY, linestyle="--", linewidth=1)
    ax.set_xlim(-0.04, 0.07)
    ax.set_ylim(-0.6, 0.6)
    ax.set_yticks([])
    ax.set_xlabel("Correct − shuffled replacement accuracy (pp)")
    ax.text(
        0.03,
        0.92,
        f"{point:.4f} pp; 95% CI [{low:.4f}, {high:.4f}]",
        transform=ax.transAxes,
        fontsize=7,
    )
    ax.text(
        0.03,
        0.07,
        "Recorded acceptance gate: +3 pp (off scale)",
        transform=ax.transAxes,
        fontsize=6.5,
        color=GRAY,
    )
    panel(ax, "a", "Paired story-cluster bootstrap")
    ax = axes[0, 1]
    counts = [
        d["paired_comparison"][key]
        for key in ["correct_better_stories", "tied_stories", "shuffled_better_stories"]
    ]
    ax.barh(range(3), counts, color=[BLUE, GRAY, INK], height=0.6, linewidth=0)
    for i, n in enumerate(counts):
        ax.text(n + 100, i, f"{n:,}", va="center", fontsize=7)
    ax.set_yticks(range(3), ["Correct wins", "Tie", "Shuffled wins"])
    ax.invert_yaxis()
    ax.set_xlim(0, 9600)
    ax.set_xlabel("Stories")
    panel(ax, "b", "A balanced outcome across stories")
    w.figure(
        "mockups",
        "conditioning_sensitivity",
        fig,
        REGEN_SCOPE
        + f" The interval is the recorded 95% story-clustered paired bootstrap, {d['paired_comparison']['cluster_bootstrap_samples']} replicates; it is not recomputed from aggregate counts. It includes zero and is far below the previously specified 3-percentage-point gate. The interval describes this rematched cohort, not held-out templates or profiles.",
        data=pd.DataFrame(
            [
                {
                    "margin_pp": point,
                    "ci_low_pp": low,
                    "ci_high_pp": high,
                    "stories": d["paired_comparison"]["stories"],
                }
            ]
        ),
    )

    fig, axes = figure(
        cols=2,
        height=2.65,
        title="Historical ReGen PoC · report token imbalance and gate errors",
    )
    confusion = np.array(
        [
            [correct["true_negatives"], correct["false_positives"]],
            [correct["false_negatives"], correct["true_positives"]],
        ]
    )
    ax = axes[0, 0]
    rates = confusion / confusion.sum(axis=1, keepdims=True) * 100
    heatmap(
        ax,
        rates,
        ["True COPY", "True EDIT"],
        ["Predict COPY", "Predict EDIT"],
        fmt=".3f",
    )
    panel(ax, "a", "Gate confusion (% within true class)")
    ax = axes[0, 1]
    counts = np.array([correct["copy_count"], correct["edit_count"]])
    shares = counts / counts.sum() * 100
    ax.barh([0, 1], shares, height=0.6, color=[GRAY, RED], linewidth=0)
    ax.set_yticks([0, 1], ["COPY positions", "EDIT positions"])
    ax.invert_yaxis()
    ax.set_xlim(0, 113)
    ax.set_xticks([0, 50, 100])
    for i, (n, value) in enumerate(zip(counts, shares)):
        ax.text(value + 1, i, f"{value:.2f}%", va="center", fontsize=7)
    ax.set_xlabel("All story tokens (%)")
    panel(ax, "b", "The task is dominated by copy tokens")
    w.figure(
        "mockups",
        "gate_confusion_and_imbalance",
        fig,
        REGEN_SCOPE
        + " Correct target conditioning. Confusion rates use true COPY/EDIT denominators; task composition uses all story tokens. High aggregate story accuracy therefore cannot substitute for replacement performance.",
        data=pd.DataFrame(
            {
                "true_class": ["copy", "edit"],
                "predicted_copy": confusion[:, 0],
                "predicted_edit": confusion[:, 1],
            }
        ),
    )
    w.table(
        "main",
        "conditioning_controls",
        [
            "Condition",
            "Replacement %",
            "Edit TPR %",
            "Copy TNR %",
            "Story %",
            "Exact stories",
        ],
        [
            [
                label,
                number(metrics[key]["replacement_accuracy"] * 100, 6),
                number(metrics[key]["tpr"] * 100, 6),
                number(metrics[key]["tnr"] * 100, 6),
                number(metrics[key]["story_token_accuracy"] * 100, 6),
                f"{metrics[key]['story_exact_match']}/{metrics[key]['sample_count']}",
            ]
            for key, label in CONTROL_LABELS.items()
        ],
        REGEN_SCOPE
        + " Controls share checkpoint, stories, labels, batch boundaries and copy threshold. An intervention changes only the encoder code immediately before projection.",
    )
    w.table(
        "appendix",
        "paired_sensitivity",
        ["Comparison", "Correct advantage (pp)", "95% paired CI (pp)"],
        [
            ["Same-layout shuffle", number(point, 6), f"[{low:.6f}, {high:.6f}]"],
            *[
                [
                    CONTROL_LABELS[key],
                    number(
                        100
                        * (
                            correct["replacement_accuracy"]
                            - metrics[key]["replacement_accuracy"]
                        ),
                        6,
                    ),
                    "Not computed",
                ]
                for key in ["zero_code", "mean_code", "source_profile"]
            ],
        ],
        REGEN_SCOPE
        + " Only the shuffled comparison has a recorded story-cluster bootstrap interval. Missing intervals are not inferred or synthesized.",
    )
    architecture(w)
    w.table(
        "appendix",
        "future_editor_protocol",
        ["Question", "Measurement", "10M VAE + DM + ReGen"],
        [
            [
                "Does z affect replacements?",
                "Correct vs same-layout shuffled, zero and source codes",
                "Not evaluated",
            ],
            [
                "Is the copy path preserved?",
                "COPY specificity and untouched-text exactness",
                "Not evaluated",
            ],
            [
                "Are replacements usable?",
                "Per-field/span accuracy, format, checksums",
                "Not evaluated",
            ],
            [
                "Is a shared identity coherent?",
                "Repeated-mention and cross-field consistency",
                "Not evaluated",
            ],
            [
                "Does it generalize?",
                "Held-out identities, templates and external corpora",
                "Not evaluated",
            ],
            [
                "Does it improve the privacy endpoint?",
                "Matched survivor leakage and utility evaluation",
                "Not evaluated",
            ],
        ],
        "Prospective evaluation mockup for the complete stack. The historical editor PoC does not establish any result for the new VAE lineage or a connected DM/editor.",
        align=r"p{1.65in}p{2.75in}p{1.6in}",
    )


def architecture(w: Writer):
    fig, axes = figure(
        height=3.4,
        title="Proposed stack · validate each stage before claiming end-to-end quality",
    )
    ax = axes[0, 0]
    ax.set_axis_off()
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.4)

    def box(x, y, width, label, color):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                width,
                0.68,
                boxstyle="round,pad=.06,rounding_size=.08",
                edgecolor=color,
                facecolor="white",
                linewidth=1.25,
            )
        )
        ax.text(x + width / 2, y + 0.34, label, ha="center", va="center", fontsize=7)

    def arrow(start, end, dashed=False):
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=10,
                color=GRAY,
                linewidth=1,
                linestyle="--" if dashed else "-",
            )
        )

    box(0.1, 3.25, 1.6, "Training / held-out\nprofiles", BLUE)
    box(2.25, 3.25, 1.55, "VAE encoder\nmu, sigma", BLUE)
    box(4.45, 3.25, 1.65, "Profile latent z", BLUE)
    box(6.8, 3.25, 2.8, "VAE decoder\nreconstructed profile", BLUE)
    for start, end in [
        ((1.8, 3.59), (2.2, 3.59)),
        ((3.9, 3.59), (4.4, 3.59)),
        ((6.2, 3.59), (6.75, 3.59)),
    ]:
        arrow(start, end)
    ax.text(
        5,
        2.75,
        "Reconstruction · format · diversity · posterior geometry",
        ha="center",
        fontsize=7,
        color=BLUE,
    )
    box(0.1, 1.55, 1.6, "Noise + layout\nconditioning", INK)
    box(2.25, 1.55, 1.55, "Learned DM\nlatent sampler", INK)
    box(4.45, 1.55, 1.65, "Sampled z", INK)
    box(6.8, 1.55, 2.8, "ReGen editor\nsource text + sampled z", RED)
    for start, end in [
        ((1.8, 1.89), (2.2, 1.89)),
        ((3.9, 1.89), (4.4, 1.89)),
        ((6.2, 1.89), (6.75, 1.89)),
    ]:
        arrow(start, end, True)
    ax.text(
        3.1,
        1.05,
        "Sampling: decoded validity + coherence",
        ha="center",
        fontsize=7,
        color=INK,
    )
    box(6.35, 0.08, 1.7, "COPY\nsource token", GRAY)
    box(8.4, 0.08, 1.5, "EDIT\nreplacement", RED)
    arrow((7.8, 1.48), (7.2, 0.85), True)
    arrow((8.8, 1.48), (9.1, 0.85), True)
    ax.text(
        0.1,
        0.30,
        "Dashed arrows: intended inference path.\nHistorical PoCs use earlier, different checkpoints.",
        fontsize=6.6,
        va="center",
        color=GRAY,
    )
    w.figure(
        "mockups",
        "stack_evaluation_map",
        fig,
        "Conceptual architecture and evaluation map, not an empirical end-to-end result. The VAE learns encodable and decodable profiles. A DM is intended to model the learned latent distribution. ReGen combines a sampled code with a source story and selects COPY or EDIT at token positions. The current implementation's token-alignment/layout constraints remain part of the protocol. Historical DM and ReGen PoCs use different source checkpoints and are not connected results for the 10M VAE lineage.",
    )
