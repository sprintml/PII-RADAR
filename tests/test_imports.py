import importlib
import importlib.util
import pkgutil

import src.edit_regen


def test_full_package_import_sweep():
    modules = [
        module.name
        for module in pkgutil.walk_packages(
            src.edit_regen.__path__, prefix="src.edit_regen."
        )
    ]
    assert modules
    # iclr_eval needs the optional `iclr-eval` extra; sweep it only when installed.
    iclr_eval_deps = ("icu", "rapidfuzz", "phonenumbers", "sklearn", "tldextract", "dateparser", "pandas")
    if not all(importlib.util.find_spec(name) for name in iclr_eval_deps):
        modules = [m for m in modules if not m.startswith("src.edit_regen.iclr_eval")]
    for module in modules:
        importlib.import_module(module)
