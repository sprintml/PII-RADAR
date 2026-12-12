"""Per-dataset readers producing the common `RawDocument` representation."""

from .base import GOLD, IGNORE, Adapter, RawDocument, RawSpan, get_adapter, list_adapters

__all__ = ["GOLD", "IGNORE", "Adapter", "RawDocument", "RawSpan", "get_adapter", "list_adapters"]
