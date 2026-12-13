"""What the `_build_*_nb` builders share: the opening magic cell and the nbformat-4 assembly."""

import json
from pathlib import Path

# Every generated notebook lives in `notebooks/` and runs from the repository root.
MAGIC = """%cd ..
%load_ext autoreload
%autoreload 2
"""
KERNELSPEC = {"display_name": "Python 3", "language": "python", "name": "python3"}


def numbered(prefix: str, cells: list[tuple[str, str]]) -> list[tuple[str, str, str]]:
    """`(kind, source)` cells as `(id, kind, source)`, ids `<prefix>-00`, `<prefix>-01`, ... in order."""
    return [(f"{prefix}-{index:02d}", kind, source) for index, (kind, source) in enumerate(cells)]


def notebook(cells: list[tuple[str, str, str]], kernelspec: dict = KERNELSPEC) -> dict:
    """The notebook as nbformat-4 JSON, from `(id, kind, source)` cells; every code cell unexecuted."""
    built = []
    for cell_id, kind, source in cells:
        cell = {"cell_type": kind, "id": cell_id, "metadata": {}, "source": source.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        built.append(cell)
    metadata = {"kernelspec": kernelspec, "language_info": {"name": "python"}}
    return {"cells": built, "metadata": metadata, "nbformat": 4, "nbformat_minor": 5}


def write(built: dict, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(built, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
