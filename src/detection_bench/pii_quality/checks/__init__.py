"""Value checkers, one module per family; importing this package registers every validator."""

from . import cards, contact, geo, identifiers, network, temporal, textlike  # noqa: F401
