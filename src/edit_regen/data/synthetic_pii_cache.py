"""Compatibility alias for :mod:`src.edit_regen.data.synthetic.cache`."""

import sys

from .synthetic import cache as _implementation

sys.modules[__name__] = _implementation
