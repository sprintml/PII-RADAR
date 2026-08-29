"""Compatibility alias for :mod:`src.edit_regen.data.synthetic.profiles`."""

import sys

from .synthetic import profiles as _implementation

sys.modules[__name__] = _implementation
