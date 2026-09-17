"""Command line for the two-phase profile-reconstruction evaluation.

    # GPU: one single-GPU Slurm job per shard, launched independently
    python -m src.edit_regen.evaluation.profile_reconstruction decode \
        --shard-rank 0 --shard-count 4 \
        preset=profile_reconstruction/vae

    # CPU, anywhere
    python -m src.edit_regen.evaluation.profile_reconstruction metrics \
        --run-dir outputs/profile_reconstruction/<name>/reconstruction_eval

    # CPU, once per corpus: the template inventory the format tables score against
    python -m src.edit_regen.evaluation.profile_reconstruction formats \
        --rows 1000000 --out data/format_inventory/ten_m_ours_1m.json

Trailing ``key=value`` arguments to ``decode`` are Hydra overrides applied to
the shared ``evaluate`` root config, read from ``evaluation.reconstruction``.

Every rank derives the same ``decode/<decode_spec_id>/`` directory from its own
config, so shards of one evaluation collect themselves without a coordinator and
shards of different evaluations cannot mix. ``metrics`` finds that directory on
its own unless a run directory holds more than one attempt.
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
        help="override evaluation.reconstruction.batch_size",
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
    metrics.add_argument(
        "--decode-spec-id",
        default=None,
        help="reduce this decode attempt; required only when a run directory "
        "holds more than one",
    )
    metrics.add_argument(
        "--force",
        action="store_true",
        help="replace an existing report that reduced a different decode",
    )
    metrics.add_argument(
        "--format-inventory",
        default=None,
        type=Path,
        help="mined template inventory; enables the field_format tables",
    )

    formats = subparsers.add_parser(
        "formats", help="CPU phase: mine the format inventory from training rows"
    )
    formats.add_argument("--out", required=True, type=Path)
    formats.add_argument("--subset", default="profiles")
    formats.add_argument(
        "--source-root",
        default=None,
        help="parquet root holding every scored field (default: dataset_full)",
    )
    formats.add_argument(
        "--rows",
        type=int,
        default=1_000_000,
        help="row budget, spread evenly across shards; 0 scans the whole subset",
    )
    formats.add_argument(
        "--fields",
        nargs="*",
        default=None,
        help="fields to inventory (default: the 10M identifier subset)",
    )
    formats.add_argument("--validation-size", type=int, default=None)
    formats.add_argument("--split-seed", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "decode":
        from src.edit_regen.config import compose_config, with_run_model_config

        from .decode import CONFIG_NAME, decode

        invalid = [item for item in args.overrides if "=" not in item]
        if invalid:
            raise SystemExit(f"Hydra overrides must be KEY=VALUE; got {invalid}")
        config = compose_config(config_name=CONFIG_NAME, overrides=args.overrides)
        # The checkpoint's own run config builds the model; the preset only
        # selects the cohort to decode.
        config = with_run_model_config(config, overrides=args.overrides)
        decode(
            config,
            shard_rank=args.shard_rank,
            shard_count=args.shard_count,
            batch_size=args.batch_size,
        )
        return
    if args.command == "formats":
        from .formats import mine_inventory, write_inventory

        options = {
            "subset": args.subset,
            "rows": args.rows or None,
        }
        if args.source_root is not None:
            options["source_root"] = args.source_root
        if args.fields:
            options["fields"] = args.fields
        if args.validation_size is not None:
            options["validation_size"] = args.validation_size
        if args.split_seed is not None:
            options["split_seed"] = args.split_seed
        inventory = mine_inventory(**options)
        path = write_inventory(args.out, inventory)
        print(f"Inventoried {inventory['rows_scanned']} rows into {path}")
        return
    from .metrics import compute_metrics

    compute_metrics(
        args.run_dir,
        example_count=args.example_count,
        decode_spec_id=args.decode_spec_id,
        force=args.force,
        format_inventory=args.format_inventory,
    )


if __name__ == "__main__":
    main()
