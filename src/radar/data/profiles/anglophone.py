"""A generated pool subset of whole, consistent anglophone profiles.

The 10.67M pool is 1.35% anglophone (``profiles`` is BR/DE/FR/IT/ES/PL/SE/DK/NL
only; ``mockaroo`` adds CN/ID/RU/PH and 79k US, 6k GB rows), while the English
benchmarks are ~100% UK/US: their ZIPCODEs are UK alphanumeric or US ZIP+4,
their STATEs are two- and three-letter codes, their COUNTRYs are
``GB``/``US``/``United Kingdom``/``United States``, none of which the pool ever
states. Rather than rewrite an existing row's address -- which would leave its
name, phone, email and national_id belonging to another country -- this
generates whole consistent en_GB/en_US/en_CA/en_AU/en_IE profiles, read like a
subset of the pool: ``len()`` and a row per ordinal.
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

from faker import Faker

from .fakers import faker_for, weighted_choice
from .source import IDENTITY_COLUMN

# No build draws these rows today: the template build teaches the short forms
# the English benchmarks write by shortening the pool's own states instead.
ANGLOPHONE_GENERATOR = "faker-anglophone-profiles-v1"
ANGLOPHONE_ID_PREFIX = "ang_"
# Fixed, so the subset is the same pool of people whatever a build's document
# seed is; the document seed still decides which of them a document draws.
DEFAULT_ANGLOPHONE_SEED = 20260912
# Ages are computed against a fixed date so a profile's age and date of birth
# agree and neither moves with the wall clock.
REFERENCE_DATE = date(2026, 9, 1)
EMAIL_DOMAINS = ("gmail.com", "outlook.com", "yahoo.com", "hotmail.com", "icloud.com", "proton.me")
EMAIL_PATTERNS = ("{given}.{last}", "{given}{last}", "{initial}{last}", "{last}.{given}",
                  "{given}.{last}{digits}", "{given}_{last}", "{initial}{last}{digits}")
NON_EMAIL = re.compile(r"[^a-z0-9]+")


def _gb(generator: Faker, rng: random.Random) -> dict[str, str]:
    postcode = generator.postcode()
    return {
        # The English benchmarks' STATE values are 96% two- and three-letter
        # codes; the pool's are 100% full regional names.
        "state": generator.administrative_unit() if rng.random() < 0.4
        else rng.choice(("ENG", "SCT", "WLS", "NIR")),
        "postcode": postcode if rng.random() < 0.7 else postcode.split(" ")[0],
        "country": weighted_choice(rng, (("United Kingdom", 0.4), ("GB", 0.4), ("UK", 0.2))),
        "national_id": generator.ssn(),
        "tax_id": generator.numerify("##########"),
        "passport": generator.numerify("#########"),
        "driver_license": generator.bothify("?????######?#??").upper(),
        "phone_number": generator.numerify(rng.choice((
            "07### ######", "+44 7### ######", "020 #### ####", "0161 ### ####",
            "+44 20 #### ####", "01### ######",
        ))),
    }


def _us(generator: Faker, rng: random.Random) -> dict[str, str]:
    return {
        "state": generator.state_abbr() if rng.random() < 0.6 else generator.state(),
        "postcode": generator.postcode() if rng.random() < 0.8 else generator.zipcode_plus4(),
        "country": weighted_choice(rng, (("United States", 0.35), ("US", 0.45), ("USA", 0.2))),
        "national_id": generator.ssn(),
        "tax_id": generator.numerify("##-#######"),
        "passport": generator.numerify("#########"),
        "driver_license": generator.bothify("?########").upper(),
        "phone_number": generator.numerify(rng.choice((
            "(###) ###-####", "###-###-####", "+1 ###-###-####", "###.###.####",
        ))),
    }


def _ca(generator: Faker, rng: random.Random) -> dict[str, str]:
    return {
        "state": generator.province_abbr() if rng.random() < 0.6 else generator.province(),
        "postcode": generator.postcode(),
        "country": weighted_choice(rng, (("Canada", 0.6), ("CA", 0.4))),
        "national_id": generator.ssn(),
        "tax_id": generator.numerify("#########RC0001"),
        "passport": generator.bothify("??######").upper(),
        "driver_license": generator.bothify("?####-#####-#####").upper(),
        "phone_number": generator.numerify(rng.choice((
            "(###) ###-####", "###-###-####", "+1 ###-###-####",
        ))),
    }


def _au(generator: Faker, rng: random.Random) -> dict[str, str]:
    return {
        "state": generator.state_abbr() if rng.random() < 0.6 else generator.state(),
        "postcode": generator.postcode(),
        "country": weighted_choice(rng, (("Australia", 0.6), ("AU", 0.4))),
        "national_id": generator.numerify("### ### ###"),
        "tax_id": generator.numerify("## ### ### ###"),
        "passport": generator.bothify("?#######").upper(),
        "driver_license": generator.numerify("#########"),
        "phone_number": generator.numerify(rng.choice((
            "04## ### ###", "+61 4## ### ###", "(02) #### ####", "(03) #### ####",
            "07 #### ####", "08 #### ####",
        ))),
    }


def _ie(generator: Faker, rng: random.Random) -> dict[str, str]:
    county = generator.county()
    return {
        "state": county if rng.random() < 0.6 else f"Co. {county}",
        "postcode": generator.postcode(),
        "country": weighted_choice(rng, (("Ireland", 0.6), ("IE", 0.4))),
        "national_id": generator.numerify("#######") + generator.bothify("??").upper(),
        "tax_id": generator.numerify("#######") + generator.bothify("?").upper(),
        "passport": generator.bothify("??#######").upper(),
        "driver_license": generator.numerify("##########"),
        "phone_number": generator.numerify(rng.choice((
            "08# ### ####", "+353 8# ### ####", "01 ### ####", "+353 1 ### ####",
            "021 ### ####",
        ))),
    }


@dataclass(frozen=True)
class AnglophoneLocale:
    """One locale of the virtual subset: its Faker locale and what varies by it."""

    locale: str
    region: str
    weight: float
    day_first: bool
    domains: tuple[str, ...]
    fields: Callable[[Faker, random.Random], dict[str, str]]


# Weighted towards the UK and the US, which is what the English benchmarks'
# address spans are: GB/United Kingdom/US/United States are 88% of their
# COUNTRY values.
ANGLOPHONE_LOCALES: tuple[AnglophoneLocale, ...] = (
    AnglophoneLocale("en_GB", "GB", 0.30, True, ("btinternet.com", "sky.com", "yahoo.co.uk"), _gb),
    AnglophoneLocale("en_US", "US", 0.40, False, ("aol.com", "comcast.net", "verizon.net"), _us),
    AnglophoneLocale("en_CA", "CA", 0.10, False, ("shaw.ca", "rogers.com", "sympatico.ca"), _ca),
    AnglophoneLocale("en_AU", "AU", 0.10, True, ("bigpond.com", "optusnet.com.au"), _au),
    AnglophoneLocale("en_IE", "IE", 0.10, True, ("eircom.net", "yahoo.ie"), _ie),
)


def _birth_date(rng: random.Random, *, day_first: bool) -> tuple[str, str]:
    """A rendered date of birth and the age it implies on ``REFERENCE_DATE``."""
    born = REFERENCE_DATE - timedelta(days=rng.randint(18 * 365, 90 * 365))
    age = (REFERENCE_DATE.year - born.year
           - ((REFERENCE_DATE.month, REFERENCE_DATE.day) < (born.month, born.day)))
    numeric = (f"{born.day:02d}/{born.month:02d}/{born.year}" if day_first
               else f"{born.month:02d}/{born.day:02d}/{born.year}")
    rendered = rng.choices(
        (numeric, f"{born.day} {born:%B} {born.year}", f"{born:%B} {born.day}, {born.year}",
         born.isoformat()),
        weights=(0.55, 0.20, 0.15, 0.10),
    )[0]
    return rendered, str(age)


def _email(generator: Faker, rng: random.Random, spec: AnglophoneLocale,
           given: str, last: str) -> str:
    parts = {
        "given": NON_EMAIL.sub("", given.casefold()),
        "last": NON_EMAIL.sub("", last.casefold()),
        "initial": NON_EMAIL.sub("", given.casefold())[:1],
        "digits": str(rng.randint(1, 99)),
    }
    domain = rng.choice(EMAIL_DOMAINS + spec.domains + (generator.domain_name(),))
    return f"{rng.choice(EMAIL_PATTERNS).format(**parts)}@{domain}"


def _street_address(generator: Faker, rng: random.Random) -> str:
    """``number street``, on one line, with an occasional unit.

    Faker's own ``street_address`` writes a unit on a second line for some
    locales; the pool's ``address`` is a single line and the address shapes
    compose the rest of the parts around it.
    """
    address = f"{generator.building_number()} {generator.street_name()}"
    if rng.random() < 0.12:
        unit = rng.choice(("Flat", "Apt", "Apt.", "Unit", "Suite"))
        return f"{unit} {rng.randint(1, 40)}{rng.choice(('', '', 'A', 'B', 'C'))}, {address}"
    return address


class AnglophoneProfiles:
    """A generated pool subset, read like ``ArrowRows``: ``len()`` and ``[ordinal]``.

    No row is stored. Ordinal ``i`` is generated from ``(seed, i)``, so every
    worker of a build -- and every later build at the same seed -- sees the
    same person at the same ordinal, and the train/validation split over the
    ordinals means what it does for the real subsets.
    """

    def __init__(self, record_count: int, *, seed: int = DEFAULT_ANGLOPHONE_SEED):
        if int(record_count) < 0:
            raise ValueError("record_count must be non-negative")
        self._count = int(record_count)
        self._seed = int(seed)

    @property
    def seed(self) -> int:
        return self._seed

    def __len__(self) -> int:
        return self._count

    def __getitem__(self, ordinal: int) -> dict[str, Any]:
        ordinal = int(ordinal)
        if not 0 <= ordinal < self._count:
            raise IndexError(f"ordinal {ordinal} outside {self._count} anglophone profiles")
        rng = random.Random(f"{ANGLOPHONE_GENERATOR}:{self._seed}:{ordinal}")
        spec = rng.choices(ANGLOPHONE_LOCALES,
                           weights=[locale.weight for locale in ANGLOPHONE_LOCALES])[0]
        generator = faker_for(spec.locale)
        generator.seed_instance(rng.getrandbits(64))

        sex = rng.choice(("male", "female"))
        given = generator.first_name_male() if sex == "male" else generator.first_name_female()
        last = generator.last_name()
        date_of_birth, age = _birth_date(rng, day_first=spec.day_first)
        card = generator.credit_card_number()
        return {
            IDENTITY_COLUMN: f"{ANGLOPHONE_ID_PREFIX}{ordinal:08d}",
            "region": spec.region,
            "sex": sex,
            "given_name": given,
            "last_name": last,
            "email": _email(generator, rng, spec, given, last),
            "date_of_birth": date_of_birth,
            "age": age,
            "city": generator.city(),
            "address": _street_address(generator, rng),
            "credit_card_number": card,
            "card_expiry": f"{rng.randint(1, 12):02d}/{rng.randint(27, 33)}",
            "cvv": "".join(str(rng.randint(0, 9)) for _ in range(4 if card.startswith("3") else 3)),
            "ip_address": ".".join((
                str(rng.choice([octet for octet in range(1, 224) if octet not in (10, 127)])),
                str(rng.randint(0, 255)), str(rng.randint(0, 255)), str(rng.randint(1, 254)),
            )),
            **spec.fields(generator, rng),
        }


__all__ = [
    "ANGLOPHONE_GENERATOR",
    "ANGLOPHONE_LOCALES",
    "NON_EMAIL",
    "REFERENCE_DATE",
    "AnglophoneLocale",
    "AnglophoneProfiles",
]
