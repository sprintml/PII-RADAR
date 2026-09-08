"""Publication tables from the same checked data used to draw figures."""

from __future__ import annotations

import numpy as np

from src.edit_regen.data.contracts import TEN_M_PROFILE_KEYS, grammar_for_keys

from .data import MEAN, SHUFFLED, Bundle
from .export import Writer, number
from .style import SUBSET_LABELS, pretty


def route_label(route):
    if route == MEAN:
        return "Mean"
    if route == SHUFFLED:
        return "Shuffled"
    return route.replace("posterior_draw_", "Draw ")


def render(b: Bundle, w: Writer):
    rows = []
    for subset in b.subsets:
        for stage in b.stages:
            filt = {"subset": subset, "epoch": stage["epoch"]}
            r = b.row("route_summary", **filt, route=MEAN)
            shuffled = b.row("route_summary", **filt, route=SHUFFLED)
            parse = b.row("validity", **filt, route=MEAN, flag="parse_valid").rate
            schema = b.row("validity", **filt, route=MEAN, flag="schema_valid").rate
            rows.append(
                [
                    SUBSET_LABELS[subset],
                    str(stage["epoch"]) + ("*" if stage["format_loss"] else ""),
                    number(r.ce_per_token),
                    number(100 * r.overall_accuracy, 2),
                    number(100 * r.value_accuracy, 2),
                    number(100 * (r.value_accuracy - shuffled.value_accuracy), 2),
                    number(100 * schema, 2),
                    number(100 * parse, 2),
                ]
            )
    w.table(
        "main",
        "reconstruction",
        [
            "Subset",
            "Epoch",
            "CE",
            "Token %",
            "Value %",
            "Gap pp",
            "Schema %",
            "Parse %",
        ],
        rows,
        "Held-out reconstruction, 10,000 profiles per subset. CE is nats/token; accuracies are token-weighted. Gap is value accuracy minus shuffled-code accuracy. Schema and canonical parse use profiles as denominator. * marks format-loss training. Full-profile and full-value exact recovery are zero for every route at every stage.",
    )

    rows = []
    for stage in b.stages:
        m = b.manifests[(stage["label"], b.subsets[0])]
        rows.append(
            [
                stage["label"],
                stage["epoch"],
                "Yes" if stage["format_loss"] else "No",
                m["checkpoint_sha256"][:16],
                m["git_commit"][:12],
            ]
        )
    w.table(
        "appendix",
        "lineage",
        [
            "Stage label",
            "Cumul. epoch",
            "Format loss",
            "Checkpoint SHA prefix",
            "Eval commit",
        ],
        rows,
        "One continued-training lineage. Cumulative epochs are the user-confirmed mapping in the supplied lineage report, not parsed from directory names or local optimizer steps. Both subsets bind to the same checkpoint per stage. Complete paths and SHA-256 identities are retained in the input manifests and bundle index.",
    )

    for subset in b.subsets:
        final = {"subset": subset, "epoch": b.final}
        rows = []
        for field in b.identifiers:
            p = b.row("field_format", **final, field=field, route=MEAN)
            t = b.row("field_format", **final, field=field, route="target")
            d = b.row("field_diversity", **final, field=field, route=MEAN)
            td = b.row("field_diversity", **final, field=field, route="target")
            rows.append(
                [
                    pretty(field),
                    int(p["values"]),
                    number(
                        p.template_match_rate if t.template_match_rate > 0 else np.nan
                    ),
                    number(t.template_match_rate),
                    number(d.effective_support, 1),
                    number(td.effective_support, 1),
                    number(d.effective_support / td.effective_support, 3),
                    number(p.exact_value_match_rate),
                ]
            )
        w.table(
            "main",
            f"identifiers_{subset}",
            ["Field", "N", "Shape", "Target", "Eff. supp.", "Target", "Ratio", "Exact"],
            rows,
            f"{SUBSET_LABELS[subset]}, epoch {b.final}, posterior mean. Shape and exact recovery are fractions. N is observed predicted nonempty values; effective support is exp(entropy). Dashes indicate no target format coverage. Matching effective support is only a marginal diversity diagnostic, not distributional equality or evidence about unconditional generation.",
        )

        rows = []
        for stage in b.stages:
            for route in b.manifests[(stage["label"], subset)]["routes"]:
                r = b.row(
                    "route_summary", stage=stage["label"], subset=subset, route=route
                )
                rows.append(
                    [
                        stage["epoch"],
                        route_label(route),
                        number(r.ce_per_token, 6),
                        number(r.overall_accuracy, 6),
                        number(r.key_accuracy, 6),
                        number(r.value_accuracy, 6),
                        f"{int(r.full_exact_count)}/{int(r.profiles)}",
                        f"{int(r.value_exact_count)}/{int(r.profiles)}",
                        number(r.eos_accuracy, 4),
                    ]
                )
        w.table(
            "appendix",
            f"all_routes_{subset}",
            [
                "Epoch",
                "Route",
                "CE",
                "Token",
                "Key",
                "Value",
                "Full exact",
                "Value exact",
                "EOS",
            ],
            rows,
            f"{SUBSET_LABELS[subset]}: every route, including all four posterior draws. Accuracies and EOS are fractions; CE is nats/token. Draws are not independent training repeats. Shuffled means mismatched profile-code conditioning, not a capability baseline.",
        )

        specs = [
            (
                "field_accuracy",
                "value_accuracy",
                "field_accuracy",
                "Value-token accuracy",
                b.fields,
                False,
                True,
                False,
            ),
            (
                "field_format",
                "template_match_rate",
                "global_format",
                "Global template match",
                b.identifiers,
                True,
                False,
                True,
            ),
            (
                "field_format",
                "region_template_match_rate",
                "regional_format",
                "Region-conditional template match",
                b.identifiers,
                True,
                False,
                True,
            ),
            (
                "field_format",
                "relaxed_template_match_rate",
                "relaxed_format",
                "Relaxed template match",
                b.identifiers,
                True,
                False,
                True,
            ),
            (
                "field_format",
                "exact_value_match_rate",
                "exact_recovery",
                "Exact whole-value recovery",
                b.identifiers,
                True,
                False,
                False,
            ),
            (
                "field_diversity",
                "effective_support",
                "effective_support",
                "Effective support = exp(entropy)",
                b.identifiers,
                True,
                False,
                False,
            ),
            (
                "field_diversity",
                "distinct_values",
                "distinct_values",
                "Number of distinct whole values",
                b.identifiers,
                True,
                False,
                False,
            ),
            (
                "field_diversity",
                "top1_share",
                "top1_share",
                "Largest whole-value mode share",
                b.identifiers,
                True,
                False,
                False,
            ),
            (
                "field_format",
                "template_total_variation",
                "template_tv",
                "Template distribution total variation",
                b.identifiers,
                True,
                False,
                False,
            ),
            (
                "field_format",
                "template_unseen_mass",
                "template_unseen_mass",
                "Template mass unseen in the held-out target cohort",
                b.identifiers,
                True,
                False,
                False,
            ),
        ]
        for table, metric, name, title, fields, target, control, coverage in specs:
            matrix = b.field_matrix(
                table, metric, subset, fields=fields, coverage=coverage
            )
            extra = None
            if target or control:
                extra = (
                    b.select(
                        table,
                        subset=subset,
                        epoch=b.final,
                        route="target" if target else SHUFFLED,
                    )
                    .set_index("field")
                    .reindex(fields)[metric]
                )
            digits = (
                1
                if metric == "effective_support"
                else 0
                if metric == "distinct_values"
                else 4
            )
            rows = [
                [
                    pretty(field),
                    *[number(v, digits) for v in matrix[i]],
                    *([number(extra.iloc[i], digits)] if extra is not None else []),
                ]
                for i, field in enumerate(fields)
            ]
            headers = [
                "Field",
                *map(str, b.epochs),
                *(["Target" if target else "Shuffle"] if extra is not None else []),
            ]
            caption = f"{SUBSET_LABELS[subset]}: {title.lower()} for all seven posterior-mean checkpoints. Column headings are cumulative epochs. "
            caption += (
                "Support/counts are absolute. "
                if metric in ("effective_support", "distinct_values")
                else "Rates/distances are fractions, not percentages. "
            )
            if coverage:
                caption += "A dash means zero target inventory coverage; no missing value is imputed. "
            if target:
                caption += "Target is the same held-out cohort's own reference, not an assumed ideal."
            if control:
                caption += "Shuffle is the final checkpoint's mismatched-code control."
            w.table("appendix", f"{name}_{subset}", headers, rows, caption)

        data = b.select("validity", subset=subset, route=MEAN)
        flags = data.flag.unique()
        values = data.pivot(index="flag", columns="epoch", values="rate").reindex(
            index=flags, columns=b.epochs
        )
        rows = [
            [
                pretty(flag),
                *[number(v) for v in values.loc[flag]],
                number(
                    b.row(
                        "validity",
                        subset=subset,
                        epoch=b.final,
                        route=SHUFFLED,
                        flag=flag,
                    ).rate
                ),
            ]
            for flag in flags
        ]
        w.table(
            "appendix",
            f"serialization_{subset}",
            ["Flag", *map(str, b.epochs), "Shuffle"],
            rows,
            f"{SUBSET_LABELS[subset]} serialization rates over 10,000 profiles. Canonical parsing includes exact text/token round trips; it does not require matching the source values. Mockaroo's complete-schema rate is limited by sparse reference profiles. Shuffle is the final-stage control.",
        )

        summary = (
            b.select("posterior_summary", subset=subset)
            .set_index("epoch")
            .reindex(b.epochs)
        )
        metrics = [
            ("kl_per_profile_mean", "KL / profile (nats)", 3),
            ("kl_per_dimension", "KL / dimension", 4),
            ("posterior_std_mean", "Posterior std: mean", 6),
            ("posterior_std_minimum", "Posterior std: min", 6),
            ("posterior_std_maximum", "Posterior std: max", 6),
            ("mean_l2_norm", "Mean norm of mu", 4),
            ("mean_squared_norm", "Mean squared norm", 4),
            ("rms_aggregate_coordinate_mean", "RMS aggregate mean", 4),
            ("mean_variance_of_mu", "Mean Var(mu)", 6),
            ("mean_expected_sigma_squared", "Mean E[sigma squared]", 6),
            ("aggregate_variance_mean", "Aggregate variance: mean", 6),
            ("aggregate_variance_minimum", "Aggregate variance: min", 6),
            ("aggregate_variance_maximum", "Aggregate variance: max", 6),
            ("active_dimensions_variance_of_mu", "Active: Var(mu) > 0.01", 0),
            ("active_dimensions_coordinate_kl", "Active: KL > 0.01", 0),
        ]
        rows = [
            [label, *[number(value, digits) for value in summary[metric]]]
            for metric, label, digits in metrics
        ]
        w.table(
            "appendix",
            f"posterior_{subset}",
            ["Metric", *map(str, b.epochs)],
            rows,
            f"{SUBSET_LABELS[subset]}, 768 coordinates (one slot). Aggregate variance obeys Var(mu) + E[sigma squared]. Standard-normal reference: posterior std 1 and aggregate variance 1. Zero KL describes equality to the prior, not an optimum for reconstruction. High KL and active coordinates distinguish concentration from classic posterior collapse.",
        )

    for field, rule, chance in [
        ("credit_card_number", "Luhn", 0.1),
        ("iban", "IBAN mod-97", 1 / 97),
    ]:
        rows = []
        for subset in b.subsets:
            target = b.row(
                "field_format",
                subset=subset,
                epoch=b.final,
                field=field,
                route="target",
            )
            for epoch in b.epochs:
                for route in b.manifests[(b.stages[0]["label"], subset)]["routes"]:
                    r = b.row(
                        "field_format",
                        subset=subset,
                        epoch=epoch,
                        route=route,
                        field=field,
                    )
                    n = int(r.checksum_checked)
                    k = round(r.checksum_valid_rate * n)
                    rows.append(
                        [
                            SUBSET_LABELS[subset],
                            epoch,
                            route_label(route),
                            f"{k}/{n}",
                            number(r.checksum_valid_rate, 6),
                            f"{int(target.checksum_checked)}/{int(target['values'])}",
                            number(target.checksum_valid_rate, 4),
                            number(chance, 6),
                        ]
                    )
        w.table(
            "appendix",
            f"checksum_{field}",
            [
                "Subset",
                "Epoch",
                "Route",
                "Valid / checked",
                "Rate",
                "Target checked/N",
                "Target rate",
                "Chance",
            ],
            rows,
            f"{rule}: all routes and checkpoints. Rates are fractions over checkable values only. Valid counts are recovered from the full-precision rate times its recorded integer denominator. Target checked/N distinguishes checkability from availability; e.g. only 3,943 Mockaroo target IBANs are checkable out of 10,000 profiles. Malformed layouts are not automatically checksum failures.",
        )

    rows = []
    for subset in b.subsets:
        for epoch in b.epochs:
            r = b.row("retrieval", subset=subset, epoch=epoch)
            rows.append(
                [
                    SUBSET_LABELS[subset],
                    epoch,
                    int(r.cohort_size),
                    number(r.retrieval_accuracy),
                    number(r.minimum_margin, 6),
                    number(r.mean_margin, 6),
                    int(r.strict_diagonal),
                ]
            )
    w.table(
        "appendix",
        "retrieval",
        [
            "Subset",
            "Epoch",
            "Cohort",
            "Accuracy",
            "Min margin",
            "Mean margin",
            "Strict diagonal",
        ],
        rows,
        "Cross-loss conditioning probe in the 32-profile equal-length cohort. Margins are nats per value token; this restricted retrieval test is not exact value recovery or full-cohort retrieval.",
    )

    rows = []
    for subset in b.subsets:
        for field in b.identifiers:
            values = []
            for table, metric in [
                ("field_accuracy", "value_accuracy"),
                ("field_format", "template_match_rate"),
                ("field_format", "exact_value_match_rate"),
            ]:
                a = b.row(table, subset=subset, epoch=14, field=field, route=MEAN)[
                    metric
                ]
                for epoch in (15, 16):
                    z = b.row(
                        table, subset=subset, epoch=epoch, field=field, route=MEAN
                    )[metric]
                    if (
                        metric == "template_match_rate"
                        and b.row(
                            table,
                            subset=subset,
                            epoch=epoch,
                            field=field,
                            route="target",
                        )[metric]
                        == 0
                    ):
                        z = np.nan
                    values.append(number(100 * (z - a), 2))
            rows.append([SUBSET_LABELS[subset], pretty(field), *values])
    w.table(
        "appendix",
        "format_stage_deltas",
        [
            "Subset",
            "Field",
            "Acc +1",
            "Acc +2",
            "Shape +1",
            "Shape +2",
            "Exact +1",
            "Exact +2",
        ],
        rows,
        "Changes in percentage points from epoch 14 to epochs 15 (+1) and 16 (+2). All identifier fields are included. Extra training and enabling format loss occur together; no causal attribution to the auxiliary loss is justified by this comparison.",
    )

    # Preserve every precommitted example verbatim in a portable text supplement.
    examples = b.select("examples", epoch=b.final)
    text = [
        "Final-stage precommitted examples; selected by global row before outputs were inspected.\n"
    ]
    for row in examples.sort_values(["subset", "global_row", "route"]).itertuples():
        text += [
            f"\n{subset_label(row.subset)} | global_row={row.global_row} | source_index={row.source_index} | {row.route}\n",
            "TARGET:\n" + row.target_text + "\n",
            "DECODED:\n" + row.decoded_text + "\n",
        ]
    (w.root / "appendix" / "examples_verbatim.txt").write_text("".join(text))
    # A compact paper table uses deterministic row 0, not best-scoring examples.
    for subset in b.subsets:
        rows = []
        for field in (
            "given_name",
            "email",
            "postcode",
            "credit_card_number",
            "card_expiry",
            "cvv",
            "passport",
            "phone_number",
        ):
            source = b.row(
                "examples", subset=subset, epoch=b.final, global_row=0, route=MEAN
            )
            target = extract_field(source.target_text, field)
            decoded = extract_field(source.decoded_text, field)
            rows.append([pretty(field), target, decoded])
        w.table(
            "appendix",
            f"example_zero_{subset}",
            ["Field", "Target (row 0)", "Epoch 16 reconstruction"],
            rows,
            f"{SUBSET_LABELS[subset]}: verbatim value excerpts from precommitted global row 0, posterior-mean route. The same eight fields are shown in both subsets; an absent field is marked as such. These illustrative excerpts are not selected for output quality and do not establish whole-profile correctness. All routes and eight precommitted profiles are in examples_verbatim.txt.",
            align=r"p{1.05in}p{2.4in}p{2.4in}",
        )


def subset_label(value):
    return SUBSET_LABELS[value]


def extract_field(text: str, field: str) -> str:
    # Do not repair malformed keys, punctuation, or values in examples.
    grammar = grammar_for_keys(TEN_M_PROFILE_KEYS)
    prefix = field + grammar.pair
    for entry in text.split(grammar.field):
        if entry.startswith(prefix):
            return entry[len(prefix) :]
    return "[absent]"
