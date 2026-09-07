"""Full evaluation reports or fast, independently tunable paper plots/tables."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from .data import (
    DEFAULT_CONFIG,
    DataError,
    collect,
    load_bundle,
    load_config,
    write_json,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=[
            "collect",
            "validate",
            "report",
            "render",
            "paper",
            "compile",
            "check-output",
        ],
    )
    parser.add_argument("--config", type=Path, help="Input catalog; defaults to paper.yaml or mia.yaml for MIA visuals")
    parser.add_argument(
        "--data-root", type=Path, help="Override the isolated data bundle directory"
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Report root, or exact paper-mode destination directory",
    )
    parser.add_argument(
        "--components",
        nargs="+",
        choices=["vae", "dm", "regen"],
        default=["vae", "dm", "regen"],
    )
    parser.add_argument("--formats", nargs="+", choices=["pdf", "svg", "png"])
    parser.add_argument("--dpi", type=int)
    parser.add_argument(
        "--visual",
        choices=[
            "global_format",
            "regional_format",
            "relaxed_format",
            "mode_concentration",
            "templates_mac_address",
            "mia_redaction",
            "mia_scrubbers",
            "mia_loss_attack",
            "mia_detection_relation",
            "mia_detection_by_reference",
            "mia_rmia_comparison",
            "mia_rmia_detection_relation",
            "mia_rmia_detection_relation_by_metric",
            "mia_loss_comparison",
            "mia_language_losses",
            "mia_scrubber_losses",
            "mia_membership_losses",
            "mia_loss_differences",
        ],
        help="One independently rendered VAE or MIA paper visual",
    )
    parser.add_argument("--recipe", type=Path, help="Paper-mode YAML tuning recipe")
    parser.add_argument(
        "--kind", choices=["plot", "table", "both"], help="Paper output kind"
    )
    parser.add_argument(
        "--watch",
        action="store_true",
        help="Keep paper-mode data/imports warm; render on recipe save",
    )
    parser.add_argument(
        "--list-visuals", action="store_true", help="List paper-mode visual names"
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Explicitly replace changed collected inputs",
    )
    parser.add_argument(
        "--tex-engine",
        default="tectonic",
        help="Tectonic executable for compile (optional external tool)",
    )
    parser.add_argument(
        "--audit-report",
        action="store_true",
        help="Compare the lineage report's rounded numeric tables to the CSVs",
    )
    parser.add_argument(
        "--contact-sheets",
        action="store_true",
        help="Write contact sheets during check-output",
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "paper" and (args.visual or "").startswith("mia_"):
            from .mia_data import DEFAULT_CONFIG as MIA_CONFIG, load_config as load_mia_config

            config = load_mia_config(args.config or MIA_CONFIG)
        else:
            config = load_config(args.config or DEFAULT_CONFIG)
        if args.data_root:
            config["data_root"] = args.data_root.resolve()
        if args.output:
            config["output_root"] = args.output.resolve()
        if args.command == "paper":
            from .paper_cli import run

            run(args, config)
            return
        if args.watch or args.visual or args.recipe or args.kind or args.list_visuals:
            parser.error(
                "--visual/--recipe/--kind/--watch/--list-visuals require paper mode"
            )
        if args.command == "check-output":
            from .quality import check_outputs

            report = check_outputs(
                config, args.components, contact_sheets=args.contact_sheets
            )
            print(json.dumps(report, indent=2))
            if not report["passed"]:
                parser.exit(1, "Output QA found issues; see quality_report.json\n")
            return
        if args.command == "compile":
            engine = shutil.which(args.tex_engine)
            if engine is None:
                raise DataError(
                    f"Tectonic executable not found: {args.tex_engine}. Supply --tex-engine PATH, or compile tables.tex with XeLaTeX."
                )
            for component in args.components:
                result = subprocess.run(
                    [
                        engine,
                        "--keep-logs",
                        str(config["output_root"] / component / "tables.tex"),
                    ],
                    check=False,
                )
                if result.returncode:
                    raise DataError(
                        f"LaTeX compilation failed for {component}; see tables.log"
                    )
            return
        if args.dpi:
            if args.dpi < 72:
                parser.error("--dpi must be at least 72")
            config["dpi"] = args.dpi
        if args.command == "collect":
            result = collect(config, refresh=args.refresh)
            print(
                f"Collected {len(result['files'])} source files and {len(result['derived_files'])} retrieval matrices into {config['data_root']}"
            )
            return
        bundle = load_bundle(config)
        checks = bundle.validation
        if args.audit_report:
            from .audit import audit_lineage_report

            checks["report_audit"] = audit_lineage_report(bundle)
            write_json(
                config["output_root"] / "lineage_report_audit.json",
                checks["report_audit"],
            )
        print(json.dumps(checks, indent=2), flush=True)
        if args.command == "validate":
            return
        from . import downstream, tables, vae
        from .export import Writer
        from .style import paper_style

        results = []
        with paper_style(config["dpi"]):
            for component in args.components:
                writer = Writer(bundle, component, formats=args.formats)
                if component == "vae":
                    vae.render(bundle, writer)
                    tables.render(bundle, writer)
                    intro = "Seven checkpoints, two subsets, six routes: the complete 10M smaller-beta lineage. Start with the main-paper diversity/fidelity figure and reconstruction/conditioning figure; the posterior and format-stage figures support more focused messages. Every number comes from the isolated plot_data snapshot. Format coverage, exact recovery, output diversity and posterior concentration are separate diagnostics. This suite does not claim unconditional sample quality, privacy, or a matched LM/Faker comparison."
                else:
                    getattr(downstream, f"render_{component}")(bundle, writer)
                    intro = (
                        downstream.DM_SCOPE
                        if component == "dm"
                        else downstream.REGEN_SCOPE
                    )
                results.append(writer.finish(introduction=intro, checks=checks))
        write_json(
            config["output_root"] / "render_manifest.json",
            {
                "components": results,
                "data_root": str(config["data_root"]),
                "config": str(config["config_path"]),
                "validation": checks,
            },
        )
        labels = {
            "vae": "VAE: main figures, appendix and tables",
            "dm": "DM: historical PoC mockups",
            "regen": "ReGen: historical PoC mockups and architecture",
        }
        index = ["# ReGen paper figure suite", ""]
        for component in args.components:
            index.extend([f"[{labels[component]}]({component}/README.md)", ""])
        index.extend(
            [
                "Vector PDF and SVG preserve the supplied 230/480-TeX-point widths; PNG previews use the configured DPI. Captions and full-precision figure CSVs accompany the plots. Each component includes a figures.pdf review book, a LaTeX table book (tables.tex), and input-ready figure snippets (figures.tex).",
                "",
                "The VAE is evaluated on reconstruction, while the earlier DM/editor PoCs use different checkpoints and datasets. No measured end-to-end claim is made. See the module README for reproduction and interpretation.",
            ]
        )
        (config["output_root"] / "README.md").write_text("\n".join(index) + "\n")
        print(f"Finished: {config['output_root'] / 'README.md'}")
    except (DataError, OSError, ValueError, TypeError) as exc:
        parser.exit(2, f"Visualization input error: {exc}\n")


if __name__ == "__main__":
    main()
