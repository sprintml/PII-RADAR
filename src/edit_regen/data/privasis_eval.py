"""Compatibility alias for :mod:`src.edit_regen.data.profiles.evaluation`."""

import sys

from .profiles import evaluation as _implementation

sys.modules[__name__] = _implementation
