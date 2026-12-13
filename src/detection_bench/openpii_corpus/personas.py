"""Persona sources: who a persona is and which PII values it carries.

`PrivasisPersonaSource` takes identity PII from Privasis-Zero profiles; `OpenPIIPersonaSource`
synthesizes a profile from OpenPII's own cleaned pools. Both share the uniqueness rules: identifier
values are substring-strict unique and all government-ID kinds share one namespace, so string-matched
attribution is never ambiguous.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Protocol

import numpy as np

from ..common.labels import PRIVASIS_KEY_BY_LABEL
from .cleaning import clean_value
from .constants import (
    AGE_LABEL,
    DATE_LABEL,
    DEFAULT_ID_LABEL,
    DEFAULT_MAX_AGE,
    DEFAULT_MIN_AGE,
    GOVERNMENT_ID_LABELS,
    GOVERNMENT_ID_NAMESPACE,
    ID_LABEL_BY_KEYWORD,
    NAME_LABELS,
    TARGET_LABELS,
    UNIQUE_LABELS,
)
from .pools import LanguagePool

# USERNAME / URL / sensitive attributes stay profile-side: they are not target labels and never land in text.
PROFILE_FIELD_BY_LABEL = {**PRIVASIS_KEY_BY_LABEL, "PASSPORTNUM": "passport_number"}
# How many pool draws to attempt before declaring a unique label's pool exhausted.
UNIQUE_DRAW_ATTEMPTS = 64

# Fixed draw order: names first (they anchor every document); AGE / DATE are derived separately.
OPENPII_PROFILE_LABELS = (
    *NAME_LABELS,
    *(label for label in TARGET_LABELS if label not in (AGE_LABEL, DATE_LABEL)),
)


def uniqueness_namespace(label: str) -> str:
    """Bucket a label shares its issued-value pool with when checking for ambiguity."""
    return GOVERNMENT_ID_NAMESPACE if label in GOVERNMENT_ID_LABELS else label


def collides(value: str, used: set[str]) -> bool:
    """True if `value` contains or is contained in an issued value, which would make attribution ambiguous."""
    return any(value in issued or issued in value for issued in used)


def years_before(day: date, years: int) -> date:
    """Shift a date back by whole years, clamping Feb 29 to Feb 28 when needed."""
    try:
        return day.replace(year=day.year - years)
    except ValueError:
        return day.replace(year=day.year - years, day=28)


def random_birthdate(age: int, rng: np.random.Generator, reference: date) -> date:
    """Uniformly sample a birthdate so the persona is exactly `age` years old on `reference`."""
    earliest = years_before(reference, age + 1) + timedelta(days=1)
    latest = years_before(reference, age)
    return earliest + timedelta(days=int(rng.integers((latest - earliest).days + 1)))


def id_label_for(id_type: str) -> str:
    """Map a Privasis `id_type` string onto the OpenPII label that should carry `id_number`."""
    lowered = id_type.strip().lower()
    for keyword, label in ID_LABEL_BY_KEYWORD:
        if keyword in lowered:
            return label
    return DEFAULT_ID_LABEL


def draw_unique(
    candidates: Sequence[str],
    used: set[str],
    rng: np.random.Generator,
    label: str,
) -> str:
    """Draw a pool value that does not collide with any issued one; raises when the pool is spent."""
    for _ in range(UNIQUE_DRAW_ATTEMPTS):
        value = str(candidates[int(rng.integers(len(candidates)))])
        if not collides(value, used):
            return value
    raise RuntimeError(f"exhausted unique values for {label}")


@dataclass(frozen=True)
class PersonaDraw:
    """One accepted persona: its stable id, full profile, and the values that may land in text."""

    user_id: str
    profile: dict[str, object]
    value_by_label: dict[str, str]

    @property
    def full_name(self) -> str:
        return f"{self.value_by_label['GIVENNAME']} {self.value_by_label['SURNAME']}".strip()


class PersonaSource(Protocol):
    """Where personas come from; `build_corpus` is agnostic to the answer."""

    def exhausted(self) -> bool:
        """True once no further persona can ever be produced."""
        ...

    def language_usable(self, pool: LanguagePool) -> bool:
        """False when this source can never produce a persona for this pool's language.

        A property of the pool, asked once before the loop: `next_persona` returning None never retires a language.
        """
        ...

    def next_persona(self, pool: LanguagePool, rng: np.random.Generator) -> PersonaDraw | None:
        """Produce the next persona for `pool`'s language; None means "candidate failed, try the next"."""
        ...


def persona_values(
    profile: Mapping[str, object],
    target_labels: Sequence[str],
    pools: Mapping[str, Sequence[str]],
    used_by_label: dict[str, set[str]],
    used_names: set[str],
    rng: np.random.Generator,
    reference_date: date,
    profile_language: str,
    profile_script: str,
) -> dict[str, str] | None:
    """Build a Privasis persona's label -> value map, or None if the profile is unusable.

    A profile whose name fails cleaning, whose age is implausible, or whose identifiers collide is rejected.
    """
    target_label_set = frozenset(target_labels)
    value_by_label: dict[str, str] = {}

    for label, field_name in PROFILE_FIELD_BY_LABEL.items():
        raw = profile.get(field_name)
        cleaned = None if raw in (None, "") else clean_value(label, raw, profile_language, profile_script)
        if cleaned is None:
            # Names anchor every document; other identity fields may simply stay absent.
            if label in NAME_LABELS:
                return None
            continue
        if label in UNIQUE_LABELS and label in target_label_set:
            if collides(cleaned, used_by_label.setdefault(uniqueness_namespace(label), set())):
                return None
        value_by_label[label] = cleaned
    if not set(NAME_LABELS) <= value_by_label.keys():
        return None
    full_name = f"{value_by_label['GIVENNAME']} {value_by_label['SURNAME']}"
    if full_name in used_names:
        return None

    age_raw = profile.get("age")
    age = int(age_raw) if isinstance(age_raw, int) or (isinstance(age_raw, str) and age_raw.strip().isdigit()) else None
    if age is None or not DEFAULT_MIN_AGE <= age <= DEFAULT_MAX_AGE:
        return None
    value_by_label[AGE_LABEL] = str(age)
    # `profile.date` contradicts `age` in 44% of records, so the birthdate is always re-derived.
    value_by_label[DATE_LABEL] = str(random_birthdate(age, rng, reference_date))

    id_number = profile.get("id_number")
    persona_id_label = id_label_for(str(profile.get("id_type", "")))
    cleaned_id = None if id_number in (None, "") else clean_value(persona_id_label, id_number, profile_language, profile_script)
    if cleaned_id is not None and persona_id_label in target_label_set:
        if collides(cleaned_id, used_by_label.setdefault(uniqueness_namespace(persona_id_label), set())):
            return None
        value_by_label[persona_id_label] = cleaned_id

    # The exact cover assigns a template for every target label, so each one must carry a value from the pools.
    for label in target_labels:
        if label in value_by_label or label not in pools:
            continue
        if label in UNIQUE_LABELS:
            used = used_by_label.setdefault(uniqueness_namespace(label), set())
            value = draw_unique(pools[label], used, rng, label)
        else:
            candidates = pools[label]
            value = str(candidates[int(rng.integers(len(candidates)))])
        value_by_label[label] = value

    for label in UNIQUE_LABELS:
        if label in value_by_label:
            used_by_label.setdefault(uniqueness_namespace(label), set()).add(value_by_label[label])
    used_names.add(full_name)
    return value_by_label


@dataclass
class PrivasisPersonaSource:
    """Personas read from mapped Privasis-Zero profiles, in a seed-determined order.

    `profile_language` "en" enforces ASCII names for the identity values; "any" accepts every script.
    """

    profiles: list[tuple[str, Mapping[str, object]]]
    reference_date: date
    profile_language: str = "en"
    profile_script: str = "Latn"
    used_by_label: dict[str, set[str]] = field(default_factory=dict)
    used_names: set[str] = field(default_factory=set)
    cursor: int = 0

    @classmethod
    def from_profiles(
        cls,
        profiles: Sequence[tuple[str, Mapping[str, object]]],
        rng: np.random.Generator,
        reference_date: date,
        profile_language: str = "en",
        profile_script: str = "Latn",
    ) -> "PrivasisPersonaSource":
        """Fix the persona order with `rng`'s first draw."""
        order = rng.permutation(len(profiles))
        return cls(
            [profiles[int(i)] for i in order], reference_date,
            profile_language=profile_language, profile_script=profile_script,
        )

    def exhausted(self) -> bool:
        return self.cursor >= len(self.profiles)

    def language_usable(self, pool: LanguagePool) -> bool:
        """Every language is servable: identity values come from the profiles, not the pool."""
        return True

    def next_persona(self, pool: LanguagePool, rng: np.random.Generator) -> PersonaDraw | None:
        user_id, profile = self.profiles[self.cursor]
        self.cursor += 1
        value_by_label = persona_values(
            profile, pool.target_labels, pool.value_pools, self.used_by_label, self.used_names,
            rng, self.reference_date, self.profile_language, self.profile_script,
        )
        if value_by_label is None:
            return None
        return PersonaDraw(user_id=user_id, profile=dict(profile), value_by_label=value_by_label)


@dataclass
class OpenPIIPersonaSource:
    """Personas synthesized from OpenPII's own cleaned per-language attribute pools.

    Profile keys are lowercase for derived fields (`age`, `birthdate`, `name`) and uppercase labels for pool draws.
    """

    reference_date: date
    min_age: int = DEFAULT_MIN_AGE
    used_by_label: dict[str, set[str]] = field(default_factory=dict)
    used_names: set[str] = field(default_factory=set)
    counter_by_language: Counter[str] = field(default_factory=Counter)

    def exhausted(self) -> bool:
        return False

    def language_usable(self, pool: LanguagePool) -> bool:
        """Whether this pool can anchor a persona at all: name pools plus one plausible age.

        These are the conditions `next_persona` can never draw its way past, so they are asked once, up front.
        """
        if not pool.value_pools.get("GIVENNAME") or not pool.value_pools.get("SURNAME"):
            return False
        return any(int(v) >= self.min_age for v in pool.value_pools.get(AGE_LABEL, ()))

    def next_persona(self, pool: LanguagePool, rng: np.random.Generator) -> PersonaDraw | None:
        # Structural checks come before the id is issued, so a rejected language does not burn numbering.
        given_pool = pool.value_pools.get("GIVENNAME")
        surname_pool = pool.value_pools.get("SURNAME")
        if not given_pool or not surname_pool:
            return None
        ages = [int(v) for v in pool.value_pools.get(AGE_LABEL, ()) if int(v) >= self.min_age]
        if not ages:
            return None

        # A draw that later fails its cover leaves at most one numbering gap per language, harmless for a stable id.
        user_id = f"openpii_{pool.language}_{self.counter_by_language[pool.language]:05d}"
        self.counter_by_language[pool.language] += 1
        target_label_set = frozenset(pool.target_labels)
        profile: dict[str, object] = {}
        value_by_label: dict[str, str] = {}

        for _ in range(UNIQUE_DRAW_ATTEMPTS):
            given = str(given_pool[int(rng.integers(len(given_pool)))])
            surname = str(surname_pool[int(rng.integers(len(surname_pool)))])
            if f"{given} {surname}" not in self.used_names:
                break
        else:
            raise RuntimeError(f"exhausted unique full names for {pool.language}")
        self.used_names.add(f"{given} {surname}")
        value_by_label["GIVENNAME"] = given
        value_by_label["SURNAME"] = surname
        profile["name"] = f"{given} {surname}"

        age = ages[int(rng.integers(len(ages)))]
        birthdate = random_birthdate(age, rng, self.reference_date)
        profile["age"] = age
        profile["birthdate"] = str(birthdate)
        value_by_label[AGE_LABEL] = str(age)
        value_by_label[DATE_LABEL] = str(birthdate)

        for label in OPENPII_PROFILE_LABELS:
            if label in value_by_label:
                continue
            candidates = pool.value_pools.get(label)
            if not candidates or label not in target_label_set:
                continue
            if label in UNIQUE_LABELS:
                used = self.used_by_label.setdefault(uniqueness_namespace(label), set())
                value = draw_unique(candidates, used, rng, label)
                used.add(value)
            else:
                value = str(candidates[int(rng.integers(len(candidates)))])
            profile[label] = value
            value_by_label[label] = value

        return PersonaDraw(user_id=user_id, profile=profile, value_by_label=value_by_label)
