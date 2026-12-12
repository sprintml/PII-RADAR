"""Import smoke test: every module of the package imports cleanly."""

import importlib
import importlib.util
import pkgutil

import src.edit_regen

# iclr_eval needs the optional `iclr-eval` extra; it is swept only when all of these are installed.
ICLR_EVAL_DEPENDENCIES = ("icu", "rapidfuzz", "phonenumbers", "sklearn", "tldextract", "dateparser", "pandas")


def test_full_package_import_sweep():
    modules = [
        module.name
        for module in pkgutil.walk_packages(src.edit_regen.__path__, prefix="src.edit_regen.")
    ]
    assert modules
    if not all(importlib.util.find_spec(name) for name in ICLR_EVAL_DEPENDENCIES):
        modules = [m for m in modules if not m.startswith("src.edit_regen.iclr_eval")]
    for module in modules:
        importlib.import_module(module)
