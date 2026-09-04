import importlib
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
    for module in modules:
        importlib.import_module(module)
