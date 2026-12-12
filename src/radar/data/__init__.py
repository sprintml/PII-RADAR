"""Public data APIs, loaded lazily to keep preprocessing imports lightweight."""

from __future__ import annotations

from ._lazy import lazy_exports

_EXPORTS = {
    "build_data_bundle": ".factory",
    "DataMode": ".factory",
}

__all__ = list(_EXPORTS)
__getattr__, __dir__ = lazy_exports(__name__, _EXPORTS)
