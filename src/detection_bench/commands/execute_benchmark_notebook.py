"""Execute a benchmark notebook in place, checkpointing outputs after each completed cell.

`--cells PREFIX` executes only the cells whose id starts with PREFIX, plus the first cell (the `%cd ..` magic), so one
section can be refreshed without re-running the cells above it; every other cell keeps its outputs. The kernel starts
in the notebook's directory, as under nbconvert.
"""

import copy
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

import nbformat
import typer
from nbclient import NotebookClient

NOTEBOOK = Path("notebooks/benchmark_eval.ipynb")
ARCHIVE_DIR = Path("notebooks/archive")
CELL_TIMEOUT_S = 1650
KERNEL_NAME = "python3"


def _log(message: str) -> None:
    print(f"{datetime.now(timezone.utc).isoformat()} {message}", flush=True)


def main(
    notebook: Annotated[Path, typer.Option(help="Notebook to execute in place.")] = NOTEBOOK,
    cells: Annotated[str | None, typer.Option(help="Execute only the cells whose id starts with this prefix.")] = None,
) -> None:
    """Execute `notebook` in place, saving it after every cell."""
    document = nbformat.read(notebook, as_version=4)
    # Preserve the pre-run notebook for recovery, including its previous figures.
    ARCHIVE_DIR.mkdir(exist_ok=True)
    (ARCHIVE_DIR / f"{notebook.stem}.before_rerun.ipynb").write_bytes(notebook.read_bytes())
    executed = document
    if cells is not None:
        # A shallow copy shares the cell objects, so the outputs land in `document`, which is what gets saved.
        executed = copy.copy(document)
        executed["cells"] = [
            cell for index, cell in enumerate(document.cells) if index == 0 or cell.get("id", "").startswith(cells)
        ]
        if len(executed["cells"]) < 2:
            raise typer.BadParameter(f"No cell id starts with {cells!r}")
        _log("executing " + ", ".join(cell.get("id", "?") for cell in executed["cells"]))

    def save(**kwargs: object) -> None:
        temporary = notebook.with_suffix(".executing.ipynb")
        nbformat.write(document, temporary)
        temporary.replace(notebook)
        _log(f"saved cell {kwargs.get('cell_index', 'final')}")

    def starting(cell: nbformat.NotebookNode, cell_index: int, **kwargs: object) -> None:
        _log(f"starting cell {cell_index} ({cell.get('id', '?')})")

    client = NotebookClient(
        executed,
        timeout=CELL_TIMEOUT_S,
        kernel_name=KERNEL_NAME,
        on_cell_executed=save,
        on_cell_start=starting,
        resources={"metadata": {"path": str(notebook.parent.resolve())}},
    )
    try:
        client.execute()
    finally:
        save()


if __name__ == "__main__":
    typer.run(main)
