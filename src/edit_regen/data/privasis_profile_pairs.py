"""Compatibility alias for :mod:`src.edit_regen.data.profiles.paired`."""

import sys

from .profiles import paired as _implementation

sys.modules[__name__] = _implementation
