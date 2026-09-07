"""One-visual recipe runner and persistent, cached edit/save/preview watcher."""

from __future__ import annotations

import json
import time
from pathlib import Path

import yaml

from .data import REPO
from .paper import PLOTS, TABLES, PaperStyle
from .paper_data import PaperData

DEFAULT_RECIPE = REPO / "config/visualization/vae_paper.yaml"
MIA_RECIPE = REPO / "config/visualization/mia_paper.yaml"


def read_recipe(path, name, *, kind=None, formats=None, dpi=None):
    recipe = yaml.safe_load(Path(path).read_text())
    if not isinstance(recipe, dict) or recipe.get("version") != 1:
        raise ValueError("Expected paper recipe version: 1")
    unknown = set(recipe) - {"version", "shared", "visuals"}
    if unknown:
        raise ValueError(f"Unknown recipe sections: {sorted(unknown)}")
    options = dict(recipe.get("shared", {}))
    local = recipe.get("visuals", {}).get(name)
    if local is None:
        raise ValueError(f"Missing recipe for {name}")
    style = {**options.pop("style", {}), **local.get("style", {})}
    options.update({key: value for key, value in local.items() if key != "style"})
    selected_kind = kind or options.pop("kind", "plot")
    options.pop("kind", None)
    selected_formats = formats or options.pop("formats", ["png"])
    options.pop("formats", None)
    digits = options.pop("digits", 1)
    if dpi is not None:
        style["dpi"] = dpi
    if selected_kind not in {"plot", "table", "both"}:
        raise ValueError("kind must be plot, table or both")
    return options, PaperStyle(**style), selected_kind, selected_formats, digits


def render_one(
    name, data, recipe=None, *, output=None, kind=None, formats=None, dpi=None
):
    """Return actual elapsed time and cache reads; no report writer or audit."""
    started, reads_before = time.perf_counter(), data.csv_reads
    if name.startswith("mia_"):
        from .mia import PLOTS as plots, TABLES as tables

        recipe = recipe or MIA_RECIPE
        component = "mia"
    else:
        plots, tables = PLOTS, TABLES
        recipe = recipe or DEFAULT_RECIPE
        component = "vae"
    options, style, kind, formats, digits = read_recipe(
        recipe, name, kind=kind, formats=formats, dpi=dpi
    )
    output = Path(output or Path(data.config["output_root"]) / "paper" / component)
    stem = output / name
    plot = None
    try:
        if kind in {"plot", "both"}:
            plot = plots[name](data, style=style, **options)
            paths = plot.save(stem, formats=formats)
            table = plot.table
        else:
            # Appearance-only options need not construct a Figure for a table.
            options = {
                k: v
                for k, v in options.items()
                if k not in {"show_target", "mode_xlim", "distinct_xlim"}
            }
            table = tables[name](data, **options)
            paths = []
        if kind in {"table", "both"}:
            paths.append(table.save(stem, digits=digits, preview=True, style=style))
            paths.append(stem.with_suffix(".table.png"))
    finally:
        if plot is not None:
            plot.close()
    return {
        "visual": name,
        "kind": kind,
        "seconds": round(time.perf_counter() - started, 4),
        "csv_reads": data.csv_reads - reads_before,
        "paths": [str(path) for path in paths],
    }


def run(args, config):
    if args.list_visuals:
        from .mia import PLOTS as mia_plots

        print("\n".join([*PLOTS, *mia_plots]))
        return
    if not args.visual:
        raise ValueError("paper mode requires --visual NAME (or --list-visuals)")
    is_mia = args.visual.startswith("mia_")
    if is_mia:
        from .mia_data import MIAData

        data = MIAData(config)
    else:
        data = PaperData(config)
    recipe = args.recipe or (MIA_RECIPE if is_mia else DEFAULT_RECIPE)
    output = (
        config["output_root"]
        if args.output
        else Path(config["output_root"]) / "paper" / ("mia" if is_mia else "vae")
    )

    def render():
        result = render_one(
            args.visual,
            data,
            recipe,
            output=output,
            kind=args.kind,
            formats=args.formats,
            dpi=args.dpi,
        )
        print(json.dumps(result), flush=True)

    if not args.watch:
        render()
        return
    print(
        f"Watching {recipe}; save to rerender only {args.visual}. Ctrl-C stops.",
        flush=True,
    )
    previous = None
    try:
        while True:
            try:
                stamp = PaperData._stamp(Path(recipe))
            except OSError:
                stamp = None
            current = stamp, data.watch_stamp()
            if current != previous:
                try:
                    render()
                except (
                    OSError,
                    ValueError,
                    KeyError,
                    TypeError,
                    yaml.YAMLError,
                ) as exc:
                    # Keep last successful preview; a partial YAML save is not fatal.
                    print(f"Preview unchanged: {exc}", flush=True)
                previous = stamp, data.watch_stamp()
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("Stopped watching.", flush=True)
