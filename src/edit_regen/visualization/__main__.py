"""Fast, independently tunable paper plots and tables."""

from __future__ import annotations

import argparse
from pathlib import Path

from .data import DataError


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["paper"])
    p.add_argument("--config", type=Path, help="Input catalog; defaults to the family's own (mia.yaml)")
    p.add_argument("--data-root", type=Path, help="Override the family's data directory")
    p.add_argument("--output", type=Path, help="Exact destination directory")
    p.add_argument("--formats", nargs="+", choices=["pdf", "svg", "png"])
    p.add_argument("--dpi", type=int)
    p.add_argument("--visual", help="One paper visual; every visual when omitted. See --list-visuals")
    p.add_argument("--family", help="Restrict a render of everything to one family (mia, extraction)")
    p.add_argument("--recipe", type=Path, help="YAML tuning recipe")
    p.add_argument("--kind", choices=["plot", "table", "both"], help="Paper output kind")
    p.add_argument("--watch", action="store_true", help="Keep data/imports warm; render on recipe save")
    p.add_argument("--list-visuals", action="store_true", help="List paper-mode visual names")
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.dpi is not None and args.dpi < 72:
        p.error("--dpi must be at least 72")
    try:
        from .paper import run

        run(args)
    except (DataError, OSError, ValueError, TypeError) as exc:
        p.exit(2, f"Visualization input error: {exc}\n")


if __name__ == "__main__":
    main()
