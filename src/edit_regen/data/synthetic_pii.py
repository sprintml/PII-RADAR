"""Compatibility alias for :mod:`src.edit_regen.data.synthetic.generator`."""

import sys

from .synthetic import generator as _implementation

sys.modules[__name__] = _implementation
