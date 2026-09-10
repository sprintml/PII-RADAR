"""Full evaluation reports, or fast independently tunable paper plots and tables."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from .data import DEFAULT_CONFIG, DataError, collect, load_bundle, load_config, write_json

COMPONENTS = ("vae", "dm", "regen")
LABELS = {
    "vae": "VAE: main figures, appendix and tables",
    "dm": "DM: historical PoC mockups",
    "regen": "ReGen: historical PoC mockups and architecture",
}
VAE_INTRO = (
    "Two main figures carry the result: the lineage figure (reconstruction, canonical validity, latent scale) and "
    "the identifier figure at the final checkpoint. Posterior views cover the variational stages only. "
    "Every number comes from the isolated plot_data snapshot. Format "
    "coverage, exact recovery, output diversity and posterior geometry are separate diagnostics. This suite does "
    "not claim unconditional sample quality, privacy, or a matched LM/Faker comparison."
)
INDEX_NOTES = (
    "Vector PDF and SVG preserve the supplied 230/480-TeX-point widths; PNG previews use the configured DPI. "
    "Captions and full-precision figure CSVs accompany the plots. Each component includes a figures.pdf review "
    "book, a LaTeX table book (tables.tex), and input-ready figure snippets (figures.tex).",
    "The VAE is evaluated on reconstruction, while the earlier DM/editor PoCs use different checkpoints and "
    "datasets. No measured end-to-end claim is made. See the module README for reproduction and interpretation.",
)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "command", choices=["collect", "validate", "report", "render", "paper", "compile", "check-output"]
    )
    p.add_argument(
        "--config",
        type=Path,
        help="Input catalog; defaults to paper.yaml, mia.yaml for MIA visuals, ddim.yaml for DDIM visuals",
    )
    p.add_argument("--data-root", type=Path, help="Override the isolated data bundle directory")
    p.add_argument("--output", type=Path, help="Report root, or exact paper-mode destination directory")
    p.add_argument("--components", nargs="+", choices=COMPONENTS, default=list(COMPONENTS))
    p.add_argument("--formats", nargs="+", choices=["pdf", "svg", "png"])
    p.add_argument("--dpi", type=int)
    p.add_argument("--refresh", action="store_true", help="Explicitly replace changed collected inputs")
    p.add_argument("--tex-engine", default="tectonic", help="Tectonic executable for compile")
    p.add_argument(
        "--audit-report", action="store_true", help="Compare the lineage report's rounded tables to the CSVs"
    )
    p.add_argument("--contact-sheets", action="store_true", help="Write contact sheets during check-output")
    paper = p.add_argument_group("paper mode")
    paper.add_argument("--visual", help="One paper visual; see --list-visuals")
    paper.add_argument("--recipe", type=Path, help="YAML tuning recipe")
    paper.add_argument("--kind", choices=["plot", "table", "both"], help="Paper output kind")
    paper.add_argument("--watch", action="store_true", help="Keep data/imports warm; render on recipe save")
    paper.add_argument("--list-visuals", action="store_true", help="List paper-mode visual names")
    return p


def compile_tables(config, components, engine):
    executable = shutil.which(engine)
    if executable is None:
        raise DataError(
            f"Tectonic executable not found: {engine}. Supply --tex-engine PATH, or compile tables.tex with XeLaTeX."
        )
    for component in components:
        result = subprocess.run(
            [executable, "--keep-logs", str(config["output_root"] / component / "tables.tex")], check=False
        )
        if result.returncode:
            raise DataError(f"LaTeX compilation failed for {component}; see tables.log")


def render_report(config, bundle, components, formats, checks):
    from . import downstream, tables, vae
    from .export import Writer
    from .style import paper_style

    # Downstream PoC mockups render only when the catalog lists their sources.
    components = [c for c in components if c == "vae" or c in config]
    results = []
    with paper_style(config["dpi"]):
        for component in components:
            writer = Writer(bundle, component, formats=formats)
            if component == "vae":
                vae.render(bundle, writer)
                tables.render(bundle, writer)
                stages = config["vae"]["stages"]
                intro = (
                    f"{len(stages)} checkpoints, {len(config['subsets'])} subsets: "
                    f"{config['vae'].get('title', 'one continued-training lineage')}. " + VAE_INTRO
                )
            else:
                getattr(downstream, f"render_{component}")(bundle, writer)
                intro = downstream.DM_SCOPE if component == "dm" else downstream.REGEN_SCOPE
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
    index = ["# ReGen paper figure suite", ""]
    for component in components:
        index += [f"[{LABELS[component]}]({component}/README.md)", ""]
    index += [INDEX_NOTES[0], "", INDEX_NOTES[1]]
    (config["output_root"] / "README.md").write_text("\n".join(index) + "\n")
    print(f"Finished: {config['output_root'] / 'README.md'}")


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        if args.command == "paper":
            from .paper import run

            run(args)
            return
        if args.watch or args.visual or args.recipe or args.kind or args.list_visuals:
            p.error("--visual/--recipe/--kind/--watch/--list-visuals require paper mode")
        if args.dpi is not None and args.dpi < 72:
            p.error("--dpi must be at least 72")
        config = load_config(args.config or DEFAULT_CONFIG)
        if args.data_root:
            config["data_root"] = args.data_root.resolve()
        if args.output:
            config["output_root"] = args.output.resolve()
        if args.dpi:
            config["dpi"] = args.dpi
        if args.command == "check-output":
            from .quality import check_outputs

            report = check_outputs(config, args.components, contact_sheets=args.contact_sheets)
            print(json.dumps(report, indent=2))
            if not report["passed"]:
                p.exit(1, "Output QA found issues; see quality_report.json\n")
            return
        if args.command == "compile":
            compile_tables(config, args.components, args.tex_engine)
            return
        if args.command == "collect":
            result = collect(config, refresh=args.refresh)
            print(
                f"Collected {len(result['files'])} source files and {len(result['derived_files'])} "
                f"retrieval matrices into {config['data_root']}"
            )
            return
        bundle = load_bundle(config)
        checks = bundle.validation
        if args.audit_report:
            from .audit import audit_lineage_report

            checks["report_audit"] = audit_lineage_report(bundle)
            write_json(config["output_root"] / "lineage_report_audit.json", checks["report_audit"])
        print(json.dumps(checks, indent=2), flush=True)
        if args.command != "validate":
            render_report(config, bundle, args.components, args.formats, checks)
    except (DataError, OSError, ValueError, TypeError) as exc:
        p.exit(2, f"Visualization input error: {exc}\n")


if __name__ == "__main__":
    main()
