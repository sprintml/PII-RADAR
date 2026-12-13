"""Import smoke tests: every module of every package imports cleanly, and `src.datagen` and `src.detection_bench` stand alone."""

import ast
import importlib
import importlib.util
import pkgutil
from pathlib import Path

import pytest

import src.datagen
import src.detection_bench
import src.leakage
import src.radar

PACKAGES = (src.datagen, src.radar, src.leakage)

# The scrubber benchmark needs the optional `detection-bench` extra; it is swept only when all of these are installed.
DETECTION_BENCH_DEPENDENCIES = (
    "bitsandbytes", "dateparser", "httpx", "icu", "matplotlib", "nbformat", "opf", "pandas", "phonenumbers",
    "pii_redaction", "presidio_analyzer", "rapidfuzz", "scipy", "scrubadub", "seaborn", "sklearn", "stdnum",
    "tldextract", "torchao", "typer",
)  # fmt: skip
# The one module outside the package the benchmark reads: the registry of PII-RADAR builds it scrubs with.
DETECTION_BENCH_OUTSIDE_IMPORTS = frozenset({"src.radar.hub.releases"})


def test_full_package_import_sweep():
    modules = [
        module.name
        for package in PACKAGES
        for module in pkgutil.walk_packages(package.__path__, prefix=f"{package.__name__}.")
    ]
    assert modules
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


def test_detection_bench_import_sweep():
    missing = [name for name in DETECTION_BENCH_DEPENDENCIES if importlib.util.find_spec(name) is None]
    if missing:
        pytest.skip(f"the detection-bench extra is not installed (missing: {', '.join(missing)})")
    package = src.detection_bench
    modules = [module.name for module in pkgutil.walk_packages(package.__path__, prefix=f"{package.__name__}.")]
    assert modules
    for module in modules:
        importlib.import_module(module)


def test_detection_bench_imports_only_itself_and_the_release_registry():
    """The benchmark carries its own copies of the value grading and corpus readers, so it never follows `src.datagen`."""
    root = Path(src.detection_bench.__path__[0])
    offenders = []
    for path in sorted(root.rglob("*.py")):
        package = ("src", "detection_bench", *path.relative_to(root).parent.parts)
        for name in _imported_modules(path, package):
            inside = f"{name}.".startswith("src.detection_bench.")
            if name == "src" or name.startswith("src.") and not inside and name not in DETECTION_BENCH_OUTSIDE_IMPORTS:
                offenders.append(f"{path.relative_to(root)}: {name}")
    assert not offenders
