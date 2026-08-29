"""Compatibility alias for :mod:`src.edit_regen.data.synthetic.conditioned`."""

import sys

from .synthetic import conditioned as _implementation

sys.modules[__name__] = _implementation
