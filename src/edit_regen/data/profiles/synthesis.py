"""Profiles fabricated when a sample is rendered, not when the pool was built.

Four rewrites applied to the profiles a sample is rendered from. None touches
the 10M parquet. Three of them are the template build's alone, so the paired
10M cache and every evaluation conditioning on pool rows are unaffected by
them; ``resample_profile_city`` is the exception and is registered in
:data:`~.pool.ROW_NORMALIZERS`, so it rewrites the pool cache too and the
reader refuses a cache built before it.

``resample_profile_street`` replaces the street of an ``ours`` address. Every
row of that subset writes its address as ``<street-type word> <city>, <number>,
<postcode>, <city>, <country>`` -- street-contains-city is 1.000 in all nine
regions -- so a model trained on it learns that a street is a type word
followed by the city. The street is redrawn from Faker's per-locale street
lexicon for the row's region; the building number, the restated ``postcode,
city, country`` tail, and every other field, are left alone.

``AnglophoneProfiles`` is a virtual pool subset. The 10.67M pool is 1.35%
anglophone (``profiles`` is BR/DE/FR/IT/ES/PL/SE/DK/NL only; ``mockaroo``
adds CN/ID/RU/PH and 79k US, 6k GB rows), while the English benchmarks are
~100% UK/US: their ZIPCODEs are UK alphanumeric or US ZIP+4, their STATEs are
two- and three-letter codes, their COUNTRYs are ``GB``/``US``/``United
Kingdom``/``United States``, none of which the pool ever states. Rather than
rewrite an existing row's address -- which would leave its name, phone, email
and national_id belonging to another country -- this generates whole
consistent en_GB/en_US/en_CA/en_AU/en_IE profiles and the build draws them
alongside the real subsets.

``resample_profile_city`` redraws a share of every subset's ``city`` from a
population-weighted gazetteer of the row's own country. The pool's cities are
Faker inventions for 38% of the Privasis training text (``Melissamouth``) and
uniform over a country's places for the rest, while 25,459 of the 25,860
well-known city names in that text are third-party copy targets, so the subject
almost never lives anywhere a reader has heard of. This is the one rewrite that
also belongs to the pool cache's contract (``pool.ROW_NORMALIZERS``), because
the cities have to be the same ones wherever a profile is read.

``mix_profile_ip_version`` rewrites half of every subset's ``ip_address`` as
IPv6. Both pool subsets and the generated rows state a dotted quad, so a cache
built without it carries no v6 address at all: an IP edit was always v4 -> v4,
and a document annotating a v6 address had only a v4 one to be rewritten to.
Unlike the other two it applies to every subset, so it is chained onto whatever
rewrite a subset already has (see ``render_row_normalizer``).

All four are seeded from the row's ``profile_id``: a profile drawn into many
documents, and drawn as both a source and a target, renders the same values
every time, so ``input_profile_id``/``label_profile_id`` still determine what
the cache says.
"""

from __future__ import annotations

import bisect
import hashlib
import ipaddress
import random
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import faker
from faker import Faker

from src.edit_regen.config.arguments import PROJECT_ROOT

from .pool import (
    CITY_RESAMPLE_NORMALIZER,
    IDENTITY_COLUMN,
    ROW_NORMALIZERS,
    address_body,
)


# --------------------------------------------------------------------------
# Street resampling for the `ours` subset
# --------------------------------------------------------------------------

STREET_RESAMPLE_NORMALIZER = "address-street-resampled-v1"
# The nine regions the `profiles` subset covers, and the Faker locale whose
# street lexicon replaces the city-derived one. A region outside this map keeps
# its address unchanged rather than borrowing another language's streets.
STREET_LOCALES: dict[str, str] = {
    "BR": "pt_BR",
    "DE": "de_DE",
    "FR": "fr_FR",
    "IT": "it_IT",
    "ES": "es_ES",
    "PL": "pl_PL",
    "SE": "sv_SE",
    "DK": "da_DK",
    "NL": "nl_NL",
}

_FAKERS: dict[str, Faker] = {}


def _faker(locale: str) -> Faker:
    """One Faker per locale per process; seeded per row, never globally."""
    instance = _FAKERS.get(locale)
    if instance is None:
        instance = _FAKERS[locale] = Faker(locale)
    return instance


def _pick(rng: random.Random, choices: tuple[tuple[str, float], ...]) -> str:
    return rng.choices([value for value, _ in choices], weights=[w for _, w in choices])[0]


def profile_seed(row: Mapping[str, Any], salt: str) -> int:
    """A stable 64-bit seed for one pool row's fabricated values."""
    identity = row.get(IDENTITY_COLUMN)
    if identity in (None, ""):
        raise ValueError(
            f"a fabricated value is seeded from {IDENTITY_COLUMN}, which this row "
            "does not carry; the pool must be materialized with its identity column"
        )
    digest = hashlib.blake2b(f"{salt}:{identity}".encode("utf-8"), digest_size=8)
    return int.from_bytes(digest.digest(), "big")


def resample_profile_street(row: Mapping[str, Any]) -> dict[str, Any]:
    """Redraw the street of a ``street, number`` address from its own locale.

    The row states the whole address, so the ``postcode, city, country`` it
    restates from its own columns is cut off (:func:`~.pool.address_body`),
    the street is redrawn inside the ``street, number`` that remains, and the
    tail is put back verbatim -- reading `rpartition` against the full string
    instead would find the country where the building number should be and
    pass every row through unchanged. An address off that template, or a region
    with no street lexicon, is passed through.
    """
    address = row.get("address")
    locale = STREET_LOCALES.get(str(row.get("region") or "").upper())
    if address in (None, "") or locale is None:
        return dict(row)
    body = address_body(row)
    tail = str(address)[len(body):]
    street, separator, number = body.rpartition(", ")
    if not separator or not street or not number[:1].isdigit():
        return dict(row)
    generator = _faker(locale)
    generator.seed_instance(profile_seed(row, STREET_RESAMPLE_NORMALIZER))
    return {**row, "address": f"{generator.street_name()}, {number}{tail}"}


def _resample_street_and_city(row: Mapping[str, Any]) -> dict[str, Any]:
    return resample_profile_city(resample_profile_street(row))


# --------------------------------------------------------------------------
# Population-weighted cities
# --------------------------------------------------------------------------

# GeoNames `cities15000` (CC BY 4.0): every place above 15,000 inhabitants, one
# tab-separated row each. Pinned by content hash rather than by date because the
# dump is regenerated daily and a build must draw from the same 34,145 places on
# every machine it runs on. The file is under the gitignored `data/` tree, so a
# fresh checkout fetches it once; the loader prints how.
GAZETTEER_PATH = "data/sources/gazetteer/cities15000.txt"
GAZETTEER_SOURCE = "https://download.geonames.org/export/dump/cities15000.zip"
GAZETTEER_SHA256 = "b0394657b839a6a480a0af5fc0220e04b723fa1c7207ef42fedb36d9f6264176"
GAZETTEER_LICENSE = "CC BY 4.0"
# Columns of the dump this reads: the place's own name, its ASCII form, the ISO
# 3166-1 alpha-2 country code, and the population the weights come from.
GAZETTEER_COLUMNS = {"name": 1, "asciiname": 2, "country": 8, "population": 14}
# How often a row's `city` is redrawn. The remaining share keeps the pool's own
# small towns and Faker inventions, which is what a document naming a place
# nobody has heard of still has to be rewritten to.
CITY_RESAMPLE_SHARE = 0.6
# Population raised to this before the draw. Below 1 it keeps a capital frequent
# without making it the only city a country ever has: at 0.75 Berlin is 9 times
# likelier than a 15,000-person town, not 228 times.
CITY_POPULATION_EXPONENT = 0.75

_GAZETTEER: dict[str, tuple[tuple[str, ...], tuple[float, ...]]] | None = None


def gazetteer_path() -> Path:
    """Where the pinned GeoNames snapshot lives, relative to the repository."""
    path = Path(GAZETTEER_PATH)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_gazetteer() -> dict[str, tuple[tuple[str, ...], tuple[float, ...]]]:
    """The pinned snapshot as ``country -> (city names, cumulative weights)``.

    Read once per process and kept, because every row of a 10M build draws from
    it. The weights are cumulative so a draw is one `bisect` rather than a walk
    over a country's places.
    """
    global _GAZETTEER
    if _GAZETTEER is not None:
        return _GAZETTEER
    path = gazetteer_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"The population-weighted city gazetteer is missing at {path}. It is "
            "under the gitignored data/ tree, so fetch the pinned snapshot once "
            f"per checkout:\n  curl -sSo /tmp/cities15000.zip {GAZETTEER_SOURCE}\n"
            f"  python -c \"import zipfile; zipfile.ZipFile('/tmp/cities15000.zip')"
            f".extractall('{path.parent}')\"\n"
            f"and check it hashes to {GAZETTEER_SHA256}."
        )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != GAZETTEER_SHA256:
        raise ValueError(
            f"{path} hashes to {digest}, not the pinned {GAZETTEER_SHA256}. "
            "GeoNames regenerates the dump daily; copy the snapshot a cache was "
            "built from rather than re-downloading it, or repin the hash and "
            "rebuild every cache that records this normalizer."
        )
    names: dict[str, list[str]] = {}
    weights: dict[str, list[float]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            country = fields[GAZETTEER_COLUMNS["country"]]
            population = int(fields[GAZETTEER_COLUMNS["population"]] or 0)
            if not country or population <= 0:
                continue
            name = fields[GAZETTEER_COLUMNS["name"]] or fields[GAZETTEER_COLUMNS["asciiname"]]
            if not name:
                continue
            country_weights = weights.setdefault(country, [])
            names.setdefault(country, []).append(name)
            country_weights.append((country_weights[-1] if country_weights else 0.0)
                                   + population ** CITY_POPULATION_EXPONENT)
    _GAZETTEER = {country: (tuple(names[country]), tuple(weights[country]))
                  for country in names}
    return _GAZETTEER


def resample_profile_city(row: Mapping[str, Any]) -> dict[str, Any]:
    """Redraw a `CITY_RESAMPLE_SHARE` share of rows' cities from their country.

    The country is the row's `region`, which all three subsets state as an ISO
    3166-1 alpha-2 code (0 of 400,000 rows leave it empty). A region the
    gazetteer does not cover keeps its city.

    `postcode` and `state` are left alone, and that is a known cost rather than
    a free choice. The claim this rewrite was written under -- that the pool's
    postcodes are format-only and never agreed with the city -- does not hold:
    measured over 100k rows, 52.6% of the postcodes seen at least twice are
    bound to exactly one city, and the frequent cities' two-character prefixes
    are the geographically correct ones (Stockholm 11x, Goteborg 41x, Malmo
    20x, Poznan 61x, Lodz 90x). So redrawing the city here *breaks* a real
    correspondence; repairing it would mean drawing the city and the postcode
    jointly, which is a larger change than this rewrite and has not been made.
    What is repaired is the `profiles` subset's address, which names the
    city twice over -- once as the street's own stem (`Alameda Lagoa Real`) and
    once in the `postcode, city, country` tail it restates. Every occurrence is
    replaced, so a row never ends up stating two different cities, whether or
    not `resample_profile_street` has already redrawn the stem away.
    """
    region = str(row.get("region") or "").upper()
    city = str(row.get("city") or "")
    entry = load_gazetteer().get(region)
    if not city or entry is None:
        return dict(row)
    rng = random.Random(profile_seed(row, CITY_RESAMPLE_NORMALIZER))
    if rng.random() >= CITY_RESAMPLE_SHARE:
        return dict(row)
    names, cumulative = entry
    drawn = names[bisect.bisect_right(cumulative, rng.random() * cumulative[-1])]
    resampled = {**row, "city": drawn}
    address = row.get("address")
    if address:
        resampled["address"] = str(address).replace(city, drawn)
    return resampled


# --------------------------------------------------------------------------
# IP version mixing
# --------------------------------------------------------------------------

IP_VERSION_NORMALIZER = "ip-address-v6-half-v1"
# How often a profile's address is rewritten as IPv6. Every source of profiles
# the build draws from states `ip_address` as a dotted quad -- the two pool
# subsets because the 10M parquet does, the generated anglophone rows because
# `AnglophoneProfiles` joins four octets -- so before this a cache carried no
# IPv6 address anywhere: an IP edit was always v4 -> v4, and a document
# annotating a v6 address had nothing but a v4 one to rewrite it to.
IPV6_SHARE = 0.5
# Global unicast, 2000::/3, which is what a public address in a log line or a
# ticket is; the same reason the generated IPv4 addresses skip 10/8 and 127/8.
IPV6_FIRST_GROUP = (0x2000, 0x3fff)
# The special-purpose prefixes IANA carves out of 2000::/3, each decided by the
# address's first two groups: IETF protocol assignments (2001::/23, which is
# Teredo, benchmarking and ORCHID), the two documentation ranges (2001:db8::/32
# and 3fff::/20) and 6to4 (2002::/16). `ipaddress.IPv6Address.is_global` knows
# them too, but which it knows moves with the interpreter version -- 3fff::/20
# was only reserved in 2024 -- and a build must render the same address for a
# profile whatever Python the worker runs.
IPV6_RESERVED_PREFIXES: tuple[tuple[int, int, int], ...] = (
    (0x2001, 0x0000, 0x0200),  # 2001::/23
    (0x2001, 0x0db8, 0x0db9),  # 2001:db8::/32
    (0x2002, 0x0000, 0x10000),  # 2002::/16
    (0x3fff, 0x0000, 0x1000),  # 3fff::/20
)


def _ipv6_reserved(first: int, second: int) -> bool:
    """Whether a first/second group pair falls in a non-routable carve-out."""
    return any(first == group and low <= second < high
               for group, low, high in IPV6_RESERVED_PREFIXES)
# How an address is laid out, and how often. `host` is a routing prefix and a
# short interface id, which is how an address is written when a machine is
# numbered by hand; `sparse` puts the zero run in the middle; `full` has no zero
# run at all, so a quarter of them are spelled out in all eight groups. Without
# this every address would compress the same way and the model would see one
# shape, which is what `ADDRESS_SHAPES` exists to avoid for street addresses.
IPV6_SHAPES: tuple[tuple[str, float], ...] = (("host", 0.5), ("sparse", 0.25), ("full", 0.25))


def _ipv6_address(rng: random.Random) -> str:
    """One global-unicast IPv6 address in RFC 5952 form (lowercase, one ``::``)."""
    while True:
        first, second = rng.randint(*IPV6_FIRST_GROUP), rng.randint(0, 0xffff)
        if not _ipv6_reserved(first, second):
            break
    groups = [first, second] + [rng.randint(0, 0xffff) for _ in range(6)]
    shape = _pick(rng, IPV6_SHAPES)
    if shape == "host":
        prefix = rng.randint(3, 4)
        groups[prefix:7] = [0] * (7 - prefix)
        groups[7] = rng.randint(1, rng.choice((0xff, 0xffff)))
    elif shape == "sparse":
        start = rng.randint(2, 5)
        run = min(rng.randint(2, 3), 7 - start)
        groups[start:start + run] = [0] * run
    # `IPv6Address.__str__` is the canonical form: leading zeros dropped and the
    # longest zero run -- the one the shape just placed -- written `::`.
    return str(ipaddress.IPv6Address(":".join(f"{group:04x}" for group in groups)))


def mix_profile_ip_version(row: Mapping[str, Any]) -> dict[str, Any]:
    """Rewrite an `IPV6_SHARE` share of the profiles' IPv4 addresses as IPv6.

    Seeded from the row's `profile_id` like every other fabricated value, so a
    profile is v4 or v6 consistently in every document it is drawn into and on
    both sides of a pair -- a document never rewrites a v4 address into a v6 one
    belonging to the same person. A row stating no address is passed through.
    """
    address = row.get("ip_address")
    if address in (None, ""):
        return dict(row)
    rng = random.Random(profile_seed(row, IP_VERSION_NORMALIZER))
    if rng.random() >= IPV6_SHARE:
        return dict(row)
    return {**row, "ip_address": _ipv6_address(rng)}


# --------------------------------------------------------------------------
# Postcode format mixing
# --------------------------------------------------------------------------

POSTCODE_FORMAT_NORMALIZER = "postcode-alphanumeric-v1"
# How often a profile's postcode is rewritten into a letter-bearing form.
#
# Every region the 10.67M pool covers but one writes its postcode in digits:
# measured over 100,000 rows, 0.7% of the postcodes carry a letter and all of
# them are Dutch (`6673 CZ`). The anglophone benchmarks are the other way up --
# 47.3% of AI4Privacy's English validation postcodes are alphanumeric (`RG7`,
# `TA2 7NJ`, `CT6 6JL`) -- and a gate trained only on digits scored 0.10 recall
# on them while scoring 0.86 on the cities beside them. Letters are what it had
# never seen in the slot.
#
# The pool cannot supply them: GB is 0.094% of its rows, CA 0.608% and IE
# 0.220%, and those mockaroo rows state no postcode at all. So the form is
# fabricated here, and deliberately without regard to the row's region -- a
# Swedish profile can end up with `SW1A 1AA`. That is the same trade
# `dates.draw_date_format` already makes when it writes a Swedish profile's
# birth date `05/17/1992`: what a document in the wild writes does not follow
# the subject's geography, and the editor has to read the slot, not the atlas.
ALPHANUMERIC_POSTCODE_SHARE = 0.25
# Real national layouts, `A` a letter and `9` a digit. The outward-only GB
# forms are not an abbreviation but what the benchmark's records actually
# carry: `TF6`, `SA1`, `GL54` and `BA15` are among its commonest postcodes.
ALPHANUMERIC_POSTCODE_LAYOUTS: tuple[tuple[str, float], ...] = (
    ("AA9 9AA", 0.18),   # GB, the commonest full form
    ("A9 9AA", 0.10),    # GB
    ("AA99 9AA", 0.07),  # GB
    ("A99 9AA", 0.05),   # GB
    ("AA9", 0.12),       # GB outward only
    ("AA99", 0.12),      # GB outward only
    ("A9", 0.05),        # GB outward only
    ("A99", 0.05),       # GB outward only
    ("A9A 9A9", 0.10),   # CA
    ("9999 AA", 0.10),   # NL
    ("A99 AAAA", 0.06),  # IE Eircode
)
# `I`, `O` and `Q` are left out: no real postcode alphabet uses all three,
# because they are the ones that read as `1` and `0`.
POSTCODE_LETTERS = "ABCDEFGHJKLMNPRSTUVWXYZ"


def _alphanumeric_postcode(rng: random.Random, digits: str) -> str:
    """Fill one drawn layout, spending the row's own digits before inventing any."""
    layout = _pick(rng, ALPHANUMERIC_POSTCODE_LAYOUTS)
    supply = list(digits)
    written = []
    for character in layout:
        if character == "A":
            written.append(rng.choice(POSTCODE_LETTERS))
        elif character == "9":
            written.append(supply.pop(0) if supply else str(rng.randint(0, 9)))
        else:
            written.append(character)
    return "".join(written)


def mix_profile_postcode_format(row: Mapping[str, Any]) -> dict[str, Any]:
    """Rewrite an `ALPHANUMERIC_POSTCODE_SHARE` share of postcodes with letters in.

    Seeded from the row's `profile_id` like every other fabricated value, so a
    profile carries the one postcode everywhere it is drawn and the text profile
    the model is conditioned on states exactly what the document says. The edit
    stays a copy from the prefix; what changes is that the gate now sees a
    postcode slot holding letters a quarter of the time.

    The `profiles` subset restates the postcode inside `address`, so both move
    together -- the same rule `resample_profile_city` follows for the city. A
    row stating no postcode is passed through.
    """
    postcode = str(row.get("postcode") or "")
    if not postcode:
        return dict(row)
    rng = random.Random(profile_seed(row, POSTCODE_FORMAT_NORMALIZER))
    if rng.random() >= ALPHANUMERIC_POSTCODE_SHARE:
        return dict(row)
    digits = "".join(character for character in postcode if character.isdigit())
    drawn = _alphanumeric_postcode(rng, digits)
    mixed = {**row, "postcode": drawn}
    address = row.get("address")
    if address:
        mixed["address"] = str(address).replace(postcode, drawn)
    return mixed


# Per-subset rewrites the *render* applies on top of `pool.ROW_NORMALIZERS`,
# by the name the manifest records. The template build and the 10M pool cache
# both render through `render_row_normalizer`, so a cached pool row and the
# prefix a document was trained against are the same string; `profiles.lm`
# renders `pool.ROW_NORMALIZERS` alone, which is what its own cache holds.
RENDER_ROW_NORMALIZERS: dict[str, tuple[str, Callable[[Mapping[str, Any]], dict[str, Any]]]] = {
    "profiles": (
        f"{STREET_RESAMPLE_NORMALIZER}+{CITY_RESAMPLE_NORMALIZER}",
        _resample_street_and_city,
    ),
}


# Chained onto every subset, with or without a per-subset rewrite of its own,
# because what they fix holds for all of them: every subset states IPv4, and
# every subset writes its postcode in digits.
RENDER_CHAIN_TAIL = f"{POSTCODE_FORMAT_NORMALIZER}+{IP_VERSION_NORMALIZER}"


def _mix_formats(row: Mapping[str, Any]) -> dict[str, Any]:
    return mix_profile_ip_version(mix_profile_postcode_format(row))


def render_row_normalizer(subset: str) -> tuple[str | None, Callable[[Mapping[str, Any]], dict[str, Any]] | None]:
    """The rewrite one subset's rows go through before rendering, and its name.

    :data:`RENDER_CHAIN_TAIL` is what the returned name always ends with, and
    the postcode mix runs before the IP mix only so the name reads in the order
    the fields do; the two touch different columns.
    """
    entry = RENDER_ROW_NORMALIZERS.get(subset) or ROW_NORMALIZERS.get(subset)
    if entry is None:
        return RENDER_CHAIN_TAIL, _mix_formats
    name, normalize = entry
    return f"{name}+{RENDER_CHAIN_TAIL}", lambda row: _mix_formats(normalize(row))


# --------------------------------------------------------------------------
# Anglophone profiles
# --------------------------------------------------------------------------

ANGLOPHONE_SUBSET = "anglophone_profiles"
ANGLOPHONE_GENERATOR = "faker-anglophone-profiles-v1"
# Generated rows a caller draws alongside the pool's 10.67M by default. The
# template build draws none -- it teaches the short forms the English
# benchmarks write by shortening the pool's own states instead -- so this is
# the replacement-warmup cache's default and nobody else's.
DEFAULT_ANGLOPHONE_PROFILES = 3_500_000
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
        "country": _pick(rng, (("United Kingdom", 0.4), ("GB", 0.4), ("UK", 0.2))),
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
        "country": _pick(rng, (("United States", 0.35), ("US", 0.45), ("USA", 0.2))),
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
        "country": _pick(rng, (("Canada", 0.6), ("CA", 0.4))),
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
        "country": _pick(rng, (("Australia", 0.6), ("AU", 0.4))),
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
        "country": _pick(rng, (("Ireland", 0.6), ("IE", 0.4))),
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

    subset = ANGLOPHONE_SUBSET
    generator_name = ANGLOPHONE_GENERATOR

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
        generator = _faker(spec.locale)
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


def anglophone_manifest(profiles: AnglophoneProfiles) -> dict[str, Any]:
    """What the cache records about the generated subset it drew from."""
    return {
        "record_count": len(profiles),
        "generator": ANGLOPHONE_GENERATOR,
        "seed": profiles.seed,
        "faker_version": faker.VERSION,
        "locales": {locale.region: locale.weight for locale in ANGLOPHONE_LOCALES},
        # These rows are generated rather than read off disk, but they are still
        # rewritten before they are rendered -- they state IPv4 like the pool
        # does -- so the subset records the same chain the pool subsets do.
        "row_normalizer": render_row_normalizer(ANGLOPHONE_SUBSET)[0],
    }


__all__ = [
    "ALPHANUMERIC_POSTCODE_LAYOUTS",
    "ALPHANUMERIC_POSTCODE_SHARE",
    "ANGLOPHONE_GENERATOR",
    "CITY_POPULATION_EXPONENT",
    "CITY_RESAMPLE_SHARE",
    "GAZETTEER_LICENSE",
    "GAZETTEER_PATH",
    "GAZETTEER_SHA256",
    "GAZETTEER_SOURCE",
    "ANGLOPHONE_LOCALES",
    "ANGLOPHONE_SUBSET",
    "DEFAULT_ANGLOPHONE_PROFILES",
    "DEFAULT_ANGLOPHONE_SEED",
    "IPV6_RESERVED_PREFIXES",
    "IPV6_SHARE",
    "IPV6_SHAPES",
    "IP_VERSION_NORMALIZER",
    "POSTCODE_FORMAT_NORMALIZER",
    "POSTCODE_LETTERS",
    "RENDER_CHAIN_TAIL",
    "RENDER_ROW_NORMALIZERS",
    "REFERENCE_DATE",
    "STREET_LOCALES",
    "STREET_RESAMPLE_NORMALIZER",
    "AnglophoneProfiles",
    "anglophone_manifest",
    "gazetteer_path",
    "load_gazetteer",
    "mix_profile_ip_version",
    "mix_profile_postcode_format",
    "profile_seed",
    "render_row_normalizer",
    "resample_profile_city",
    "resample_profile_street",
]
