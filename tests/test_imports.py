"""Import smoke tests: every module of every package imports cleanly, and `src.datagen` stands alone."""

import ast
import importlib
import importlib.util
import pkgutil
from pathlib import Path

import src.datagen
import src.edit_regen
import src.leakage

PACKAGES = (src.datagen, src.edit_regen, src.leakage)

# iclr_eval needs the optional `iclr-eval` extra; it is swept only when all of these are installed.
ICLR_EVAL_DEPENDENCIES = ("icu", "rapidfuzz", "phonenumbers", "sklearn", "tldextract", "dateparser", "pandas")


def test_full_package_import_sweep():
    modules = [
        module.name
        for package in PACKAGES
        for module in pkgutil.walk_packages(package.__path__, prefix=f"{package.__name__}.")
    ]
    assert modules
    if not all(importlib.util.find_spec(name) for name in ICLR_EVAL_DEPENDENCIES):
        modules = [m for m in modules if not m.startswith("src.edit_regen.iclr_eval")]
    for module in modules:
        importlib.import_module(module)


def _imported_modules(path: Path, package: tuple[str, ...]) -> list[str]:
    """Every module one source file imports, relative imports resolved against its package."""
    names = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = package[: len(package) - (node.level - 1)] if node.level else ()
            names.append(".".join((*base, *filter(None, [node.module]))))
    return names


def test_datagen_imports_nothing_from_the_training_package():
    """The training package may read `src.datagen`; the reverse would tie data creation to torch."""
    root = Path(src.datagen.__path__[0])
    offenders = []
    for path in sorted(root.rglob("*.py")):
        package = ("src", "datagen", *path.relative_to(root).parent.parts)
        for name in _imported_modules(path, package):
            if name == "src" or name.startswith("src.") and not f"{name}.".startswith("src.datagen."):
                offenders.append(f"{path.relative_to(root)}: {name}")
    assert not offenders
