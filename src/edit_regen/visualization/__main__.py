"""Render the paper's figures (by default all of them), or preview panels, once or on every recipe and input change."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import yaml

from . import paper
from .data import DataError, stamp
from .paper import FIGURES, families, visual_index


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--visual", nargs="+", help="Only these figures or panels (see --list-visuals)")
    p.add_argument("--config", type=Path, help="Recipe directory: figures.yaml and panels/ (config/visualization)")
    p.add_argument("--output", type=Path, help="Exact destination directory")
    p.add_argument("--dpi", type=int)
    p.add_argument("--watch", action="store_true", help="Keep data warm; rerender on recipe or input change")
    p.add_argument("--list-visuals", action="store_true", help="List the figures, then every panel")
    return p


def select(args):
    """The selected visuals by family: every figure by default, else the named figures and panels."""
    if not args.visual:
        figures = families()[Path(FIGURES).stem]
        return {figures: figures.visuals()}
    index = visual_index()
    if unknown := sorted(set(args.visual) - set(index)):
        raise ValueError(f"Unknown visuals {unknown}; see --list-visuals")
    groups = {}
    for name in index:
        if name in args.visual:
            groups.setdefault(index[name], []).append(name)
    return groups


def run(args):
    if args.config:
        # Every lookup, a row's panels among them, reads this directory.
        paper.CONFIG_DIR = args.config.resolve()
    if args.list_visuals:
        index = visual_index()
        figures = [name for name, family in index.items() if family.recipe.name == FIGURES]
        print("\n".join(figures + [name for name in index if name not in figures]))
        return
    jobs = [(family, names, family.data()) for family, names in select(args).items()]
    if not args.watch:
        for job in jobs:
            _render(*job, args)
        return
    _watch(jobs, args)


def _render(family, names, data, args):
    for name in names:
        result = family.render(name, data, output=args.output, dpi=args.dpi)
        print(json.dumps(result), flush=True)


def _watch(jobs, args):
    """Rerender a job whenever its recipe or an input it read changes, until interrupted."""
    recipes = ", ".join(str(family.recipe) for family, _, _ in jobs)
    print(f"Watching {recipes}; save to rerender {sum(len(names) for _, names, _ in jobs)} visuals. "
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
                    _render(family, names, data, args)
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
