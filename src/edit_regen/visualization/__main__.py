"""Render the paper visuals: one, one family's or all of them, once or on every recipe and input change."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import yaml

from .paper import (
    FAMILIES,
    DataError,
    LiveFiles,
    family_of,
    list_visuals,
    load_recipe,
    render_one,
)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--visual",
        help="One visual; every visual of every family when omitted (see --list-visuals)",
    )
    p.add_argument("--family", help=f"Only this family's visuals: {', '.join(FAMILIES)}")
    p.add_argument("--config", type=Path, help="A family's input catalog, in place of its own")
    p.add_argument("--recipe", type=Path, help="A family's recipe, in place of its own")
    p.add_argument("--data-root", type=Path, help="Override the family's data directory")
    p.add_argument("--output", type=Path, help="Exact destination directory")
    p.add_argument("--formats", nargs="+", choices=["pdf", "png", "tex"])
    p.add_argument("--dpi", type=int)
    p.add_argument(
        "--watch",
        action="store_true",
        help="Keep data warm; rerender on recipe or input change",
    )
    p.add_argument("--list-visuals", action="store_true")
    return p


def _jobs(args, names):
    """One job per family: its visuals, its warm data cache, its recipe and output directory."""
    groups = {}
    for name in names:
        groups.setdefault(family_of(name).name, []).append(name)
    if len(groups) > 1 and (args.config or args.recipe):
        raise ValueError("--config/--recipe belong to one family; select it with --family or --visual")
    jobs = []
    for key, group in groups.items():
        family = FAMILIES[key]
        data = family.data(args.config, data_root=args.data_root and args.data_root.resolve())
        jobs.append(
            (
                group,
                data,
                Path(args.recipe or family.recipe),
                args.output or family.output,
            )
        )
    return jobs


def run(args):
    if args.list_visuals:
        print("\n".join(list_visuals()))
        return
    # A recipe names its visuals, so one given on the command line is rendered whole.
    if args.visual:
        names = [args.visual]
    elif args.recipe:
        names = list(load_recipe(args.recipe)["visuals"])
    else:
        names = list_visuals()
    if args.family:
        if args.family not in FAMILIES:
            raise ValueError(f"Unknown family {args.family!r}; choose from {sorted(FAMILIES)}")
        names = [name for name in names if family_of(name).name == args.family]
    if not names:
        raise ValueError("No visual selected")
    jobs = _jobs(args, names)

    def render(group, data, recipe, output):
        for name in group:
            print(
                json.dumps(
                    render_one(
                        name,
                        data,
                        recipe,
                        output=output,
                        formats=args.formats,
                        dpi=args.dpi,
                    )
                ),
                flush=True,
            )

    if not args.watch:
        for job in jobs:
            render(*job)
        return
    recipes = ", ".join(str(recipe) for _, _, recipe, _ in jobs)
    selected = args.visual or f"all {len(names)} visuals"
    print(f"Watching {recipes}; save to rerender {selected}. Ctrl-C stops.", flush=True)

    def state(data, recipe):
        try:
            stamp = LiveFiles.stamp(recipe)
        except OSError:
            stamp = None
        return stamp, data.watch_stamp()

    previous = [None] * len(jobs)
    try:
        while True:
            for index, (group, data, recipe, output) in enumerate(jobs):
                # Recorded before rendering, so a save that lands mid-render is
                # seen on the next tick instead of being swallowed.
                current = state(data, recipe)
                if current == previous[index]:
                    continue
                previous[index] = current
                try:
                    render(group, data, recipe, output)
                except (
                    OSError,
                    ValueError,
                    KeyError,
                    TypeError,
                    yaml.YAMLError,
                ) as exc:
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
