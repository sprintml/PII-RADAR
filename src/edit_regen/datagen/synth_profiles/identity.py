"""Names, and everything derived from them: username, e-mail, employer, URL, birth date, age.

The derived fields exist for corroboration: a name spelled inside an e-mail local part is the only
positive evidence the validator has for names and usernames. Non-Latin names derive them from the
romanised spelling `names-dataset` carries; a name with no Latin spelling gets none.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache
from typing import Protocol

import numpy as np

from ..common.text import ascii_name_token
from ..common.text import is_latin_script as is_latin
from . import emails, tables
from .constants import MAX_AGE, MIN_AGE
from .rng import derive_seed

# Chosen by a hash of the profile id, not the RNG stream, so adding a pattern shifts no other field.
USERNAME_PATTERNS = (
    "{given}{family}",
    "{given}_{family}",
    "{given}.{family}",
    "{given_initial}{family}{digits}",
    "{given}{digits}",
    "{family}{given_initial}{digits}",
)

SEX_VALUES = ("female", "male", "non-binary")
# The Privasis sex distribution used across the repo.
SEX_WEIGHTS = (0.60, 0.39, 0.01)


class NameDraw(Protocol):
    """What `pick_name` needs from a pool: a name per uniform draw, conditioned on sex."""

    def draw_given(self, sex: str, uniform: float) -> str: ...

    def draw_family(self, sex: str, uniform: float) -> str: ...


@dataclass(frozen=True)
class NamePair:
    """A name and the Latin spelling the derived fields are built from."""

    given: str
    family: str
    given_latin: str
    family_latin: str

    @property
    def is_romanised(self) -> bool:
        """Whether a Latin spelling exists *and* differs from the name (`_romanise` returns `''` when it cannot)."""
        return bool(self.given_latin) and bool(self.family_latin) and (
            (self.given, self.family) != (self.given_latin, self.family_latin)
        )


def script_for_name(text: str) -> str | None:
    """The Unicode script of a name, or None when it is mixed, which disables the script-consistency check."""
    scripts = set()
    for char in text:
        if not char.isalpha():
            continue
        name = unicodedata.name(char, "")
        for script, tag in (("Latn", "LATIN"), ("Cyrl", "CYRILLIC"), ("Grek", "GREEK"),
                            ("Hang", "HANGUL"), ("Hans", "CJK"), ("Jpan", "HIRAGANA"),
                            ("Jpan", "KATAKANA")):
            if tag in name:
                scripts.add(script)
                break
        else:
            return None
    if len(scripts) != 1:
        return None
    return scripts.pop()


def compose_name(pair: NamePair, region: str) -> str:
    """The full name in the country's own order."""
    if region in tables.FAMILY_NAME_FIRST_REGIONS:
        return f"{pair.family} {pair.given}"
    return f"{pair.given} {pair.family}"


def sex_for(profile_id: str) -> str:
    """Weighted and hash-derived; never inferred from the name."""
    draw = (derive_seed("sex", profile_id) % 10_000) / 10_000
    cumulative = 0.0
    for value, weight in zip(SEX_VALUES, SEX_WEIGHTS):
        cumulative += weight
        if draw < cumulative:
            return value
    return SEX_VALUES[-1]


def _fill(pattern: str, given: str, family: str, digits: int) -> str:
    """Fill a local-part or handle pattern. `digits` is rendered whole, never truncated."""
    return pattern.format(
        given=given,
        family=family,
        given_initial=given[:1],
        family_initial=family[:1],
        digits=f"{digits:02d}",
    )


def _tokens(pair: NamePair) -> tuple[str, str] | None:
    given, family = ascii_name_token(pair.given_latin), ascii_name_token(pair.family_latin)
    if not given or not family:
        return None
    return given, family


def email_plan_for(
    profile_id: str,
    pair: NamePair,
    domain: str,
    *,
    region: str,
    born: date,
    unique: int,
    mix: emails.EmailMix,
) -> emails.LocalPartPlan | None:
    """The local-part plan for this record, or None when the name yields no ASCII at all."""
    tokens = _tokens(pair)
    if tokens is None:
        return None
    given, family = tokens
    return emails.plan_local_part(
        profile_id,
        given=given,
        family=family,
        born=born,
        unique=unique,
        mix=mix,
        cell=mix.cell(region, domain),
    )


def username_for(profile_id: str, pair: NamePair, index: int) -> str | None:
    """A handle built from the same identity; the digits are the whole index, so handles stay unique at 10M."""
    tokens = _tokens(pair)
    if tokens is None:
        return None
    given, family = tokens
    pattern = USERNAME_PATTERNS[derive_seed("username-pattern", profile_id) % len(USERNAME_PATTERNS)]
    handle = _fill(pattern, given, family, index)
    if "{digits}" not in pattern:
        handle = f"{handle}{index}"
    return handle


def email_domains_for(region: str) -> tuple[str, ...]:
    """The country's own providers plus the global ones, never a reserved or example domain."""
    return tuple(tables.EMAIL_DOMAINS_BY_REGION.get(region, ())) + tables.GLOBAL_EMAIL_DOMAINS


def employer_for(family_name: str, language: str, rng: np.random.Generator) -> str:
    suffixes = tables.EMPLOYER_SUFFIX_BY_LANGUAGE.get(language, tables.DEFAULT_EMPLOYER_SUFFIXES)
    return f"{family_name} {suffixes[int(rng.integers(0, len(suffixes)))]}"


@lru_cache(maxsize=512)
def usable_cctld(region: str) -> str:
    """The country's own suffix if the Public Suffix List registers it (`za` is not; `co.za` is), else `com`."""
    from ..pii_quality.checks.contact import registrable_suffix

    candidate = region.lower()
    if len(candidate) == 2 and registrable_suffix(f"example.{candidate}") == candidate:
        return candidate
    return "com"


def employer_domain(employer: str, region: str) -> str | None:
    """A company domain slug on a PSL-registered suffix, or None when the employer name yields no ASCII."""
    slug = ascii_name_token(employer.split()[0])
    return f"{slug}.{usable_cctld(region)}" if slug else None


def url_for(employer: str, region: str) -> str | None:
    domain = employer_domain(employer, region)
    return f"https://www.{domain}" if domain else None


def _years_before(day: date, years: int) -> date:
    """Shift a date back by whole years, clamping Feb 29 to Feb 28 when needed."""
    try:
        return day.replace(year=day.year - years)
    except ValueError:
        return day.replace(year=day.year - years, day=28)


def birthdate_for(rng: np.random.Generator, reference: date) -> tuple[date, int]:
    """A birth date sampled uniformly inside the drawn age's exact calendar window.

    Calendar arithmetic, not `age * 365.25`, so `years_between(born, reference)` equals the drawn age.
    """
    age = int(rng.integers(MIN_AGE, MAX_AGE + 1))
    earliest = _years_before(reference, age + 1) + timedelta(days=1)
    latest = _years_before(reference, age)
    born = earliest + timedelta(days=int(rng.integers((latest - earliest).days + 1)))
    return born, age


def years_between(born: date, reference: date) -> int:
    """Whole years, computed the way `checks.temporal` computes them."""
    return reference.year - born.year - ((reference.month, reference.day) < (born.month, born.day))


def pick_name(pool: NameDraw, sex: str, rng: np.random.Generator) -> NamePair:
    """Draw a weighted, sex-conditioned given and family name, with Latin spellings; exactly two RNG draws."""
    given = pool.draw_given(sex, float(rng.random()))
    family = pool.draw_family(sex, float(rng.random()))
    return NamePair(
        given=given,
        family=family,
        given_latin=given if is_latin(given) else _romanise(given),
        family_latin=family if is_latin(family) else _romanise(family),
    )


def _romanise(text: str) -> str:
    """Best-effort Latin spelling, or `''` when there is none; callers must treat `''` as absent."""
    return ascii_name_token(text)
