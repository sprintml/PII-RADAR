"""Faker instances and weighted draws shared by the profile fabricators."""

from __future__ import annotations

import random

from faker import Faker

_FAKERS: dict[str, Faker] = {}


def faker_for(locale: str) -> Faker:
    """One Faker per locale per process; seeded per row, never globally."""
    instance = _FAKERS.get(locale)
    if instance is None:
        instance = _FAKERS[locale] = Faker(locale)
    return instance


def weighted_choice(rng: random.Random, choices: tuple[tuple[str, float], ...]) -> str:
    """One value of ``(value, weight)`` pairs, drawn with ``rng.choices``."""
    return rng.choices([value for value, _ in choices], weights=[w for _, w in choices])[0]


__all__ = ["faker_for", "weighted_choice"]
