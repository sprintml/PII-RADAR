"""Command line for the CPU phase of the ReGen copy/edit evaluation.

    # Re-derive one task's CSV tables from its per-record artifacts
    python -m src.edit_regen.evaluation.regen metrics \
        --run-dir evaluation_outputs/artifacts/<run>/<task>

    # Roll every task of a checkpoint up into one report bundle
    python -m src.edit_regen.evaluation.regen report \
        --root evaluation_outputs/artifacts

The GPU phase is ``python -m src.edit_regen.evaluate``; there is deliberately no
``decode`` subcommand here, so there is only ever one way to launch a run.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.edit_regen.evaluation.regen",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    metrics = subparsers.add_parser(
        "metrics", help="write metric CSVs from one task's record shards"
    )
    metrics.add_argument("--run-dir", required=True, type=Path)
    metrics.add_argument(
        "--metrics-json",
        type=Path,
        default=None,
        help="the frozen <task>_*_metrics.json to cross-check against",
    )

    report = subparsers.add_parser(
        "report", help="roll several tasks up into one per-checkpoint bundle"
    )
    report.add_argument("--root", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "metrics":
        from .metrics import compute_metrics

        compute_metrics(args.run_dir, metrics_json_path=args.metrics_json)
        return
    from .report import build_report_bundle

    build_report_bundle(args.root)


if __name__ == "__main__":
    main()
