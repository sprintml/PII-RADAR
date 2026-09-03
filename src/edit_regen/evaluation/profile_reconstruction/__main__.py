"""Command line for the two-phase profile-reconstruction evaluation.

    # GPU, under Slurm
    sbatch slurm/profile_reconstruction_eval.sbatch \
        preset=profile_reconstruction/vae_qformer_warm_start

    # CPU, anywhere
    python -m src.edit_regen.evaluation.profile_reconstruction metrics \
        --run-dir outputs/profile_reconstruction/<name>/reconstruction_eval

Trailing ``key=value`` arguments to ``decode`` are Hydra overrides applied to
the ``evaluate_profile_reconstruction`` root config.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.edit_regen.evaluation.profile_reconstruction",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    decode = subparsers.add_parser(
        "decode", help="GPU phase: encode and decode a held-out cohort (Slurm only)"
    )
    decode.add_argument("--shard-rank", type=int, default=0)
    decode.add_argument("--shard-count", type=int, default=1)
    decode.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="override reconstruction_eval.batch_size",
    )
    decode.add_argument(
        "overrides",
        nargs="*",
        metavar="KEY=VALUE",
        help="Hydra overrides, e.g. preset=profile_reconstruction/vae",
    )

    metrics = subparsers.add_parser(
        "metrics", help="CPU phase: write metric CSVs from a decode directory"
    )
    metrics.add_argument("--run-dir", required=True, type=Path)
    metrics.add_argument("--example-count", type=int, default=8)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "decode":
        from src.edit_regen.config import compose_config

        from .decode import CONFIG_NAME, decode

        invalid = [item for item in args.overrides if "=" not in item]
        if invalid:
            raise SystemExit(f"Hydra overrides must be KEY=VALUE; got {invalid}")
        config = compose_config(config_name=CONFIG_NAME, overrides=args.overrides)
        decode(
            config,
            shard_rank=args.shard_rank,
            shard_count=args.shard_count,
            batch_size=args.batch_size,
        )
        return
    from .metrics import compute_metrics

    compute_metrics(args.run_dir, example_count=args.example_count)


if __name__ == "__main__":
    main()
