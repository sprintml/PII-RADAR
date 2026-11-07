"""Render the paper visuals: one, some, one family's or all of them, once or on every recipe and input change."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import yaml

from .data import DataError, stamp
from .paper import FORMATS, Family, families


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--visual", nargs="+", help="Only these visuals (see --list-visuals)")
    p.add_argument("--family", nargs="+", help="Only these families' visuals")
    p.add_argument("--recipe", type=Path, help="Render this recipe file in place of the shipped families")
    p.add_argument("--data-root", type=Path, help="Read the selected family's data from here")
    p.add_argument("--output", type=Path, help="Exact destination directory")
    p.add_argument("--formats", nargs="+", choices=FORMATS)
    p.add_argument("--dpi", type=int)
    p.add_argument("--watch", action="store_true", help="Keep data warm; rerender on recipe or input change")
    p.add_argument("--list-visuals", action="store_true")
    return p


def select(args):
    """The selected visuals by family, in render order."""
    found = {Family(args.recipe).name: Family(args.recipe)} if args.recipe else families()
    if unknown := set(args.family or ()) - set(found):
        raise ValueError(f"Unknown families {sorted(unknown)}; choose from {sorted(found)}")
    chosen = {name: family for name, family in found.items() if not args.family or name in args.family}
    groups = {family: [v for v in family.visuals() if not args.visual or v in args.visual] for family in chosen.values()}
    listed = {name for names in groups.values() for name in names}
    if unknown := set(args.visual or ()) - listed:
        raise ValueError(f"Unknown visuals {sorted(unknown)}; see --list-visuals")
    groups = {family: names for family, names in groups.items() if names}
    if not groups:
        raise ValueError("No visual selected")
    if args.data_root and len(groups) > 1:
        raise ValueError("--data-root belongs to one family; select it with --family or --visual")
    return groups


def run(args):
    groups = select(args)
    if args.list_visuals:
        print("\n".join(name for names in groups.values() for name in names))
        return
    data_root = args.data_root and args.data_root.resolve()
    jobs = [(family, names, family.data(data_root)) for family, names in groups.items()]

    def render(family, names, data):
        for name in names:
            result = family.render(name, data, output=args.output, formats=args.formats, dpi=args.dpi)
            print(json.dumps(result), flush=True)

    if not args.watch:
        for job in jobs:
            render(*job)
        return
    recipes = ", ".join(str(family.recipe) for family, _, _ in jobs)
    print(f"Watching {recipes}; save to rerender {sum(len(names) for names in groups.values())} visuals. "
          "Ctrl-C stops.", flush=True)  # fmt: skip
    previous = [None] * len(jobs)
    try:
        while True:
            for index, (family, names, data) in enumerate(jobs):
                # Recorded before rendering, so a save that lands mid-render is
                # seen on the next tick instead of being swallowed.
                current = stamp(family.recipe), data.watch_stamp()
                if current == previous[index]:
                    continue
                previous[index] = current
                try:
                    render(family, names, data)
                except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
                    # Keep the last successful preview; a partial YAML save is not fatal.
                    print(f"Preview unchanged: {exc}", flush=True)
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("Stopped watching.", flush=True)


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.dpi is not None and args.dpi < 72:
        p.error("--dpi must be at least 72")
    try:
        run(args)
    except (DataError, OSError, ValueError, TypeError) as exc:
        p.exit(2, f"Visualization input error: {exc}\n")


if __name__ == "__main__":
    main()
