"""Compatibility alias for :mod:`src.edit_regen.data.profiles.reconstruction`."""

import sys

from .profiles import reconstruction as _implementation

sys.modules[__name__] = _implementation
