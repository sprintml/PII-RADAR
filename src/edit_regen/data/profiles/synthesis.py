"""Profiles fabricated when a sample is rendered, not when the pool was built.

Four rewrites applied to the profiles a sample is rendered from. None touches
the 10M parquet. Three of them are the template build's alone, so the paired
10M cache and every evaluation conditioning on pool rows are unaffected by
them; ``resample_profile_city`` is the exception and is registered in
:data:`ROW_NORMALIZERS`, so it rewrites the pool cache too and the reader
refuses a cache built before it.

``resample_profile_street`` replaces the street of an ``ours`` address. Every
row of that subset writes its address as ``<street-type word> <city>, <number>,
<postcode>, <city>, <country>`` -- street-contains-city is 1.000 in all nine
regions -- so a model trained on it learns that a street is a type word
followed by the city. The street is redrawn from Faker's per-locale street
lexicon for the row's region; the building number, the restated ``postcode,
city, country`` tail, and every other field, are left alone.

The generated anglophone subset (:mod:`.anglophone`) is rendered through the
same chain as the pool's subsets, which :func:`anglophone_manifest` records.

``resample_profile_city`` redraws a share of every subset's ``city`` from a
population-weighted gazetteer of the row's own country. The pool's cities are
Faker inventions for 38% of the Privasis training text (``Melissamouth``) and
uniform over a country's places for the rest, while 25,459 of the 25,860
well-known city names in that text are third-party copy targets, so the subject
almost never lives anywhere a reader has heard of. This is the one rewrite that
also belongs to the pool cache's contract (``ROW_NORMALIZERS``), because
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
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import faker

from src.edit_regen.config.arguments import PROJECT_ROOT

from ..formats import ANGLOPHONE_SUBSET_NAME
from .address_parts import address_body
from .anglophone import (
    ANGLOPHONE_GENERATOR,
    ANGLOPHONE_LOCALES,
    AnglophoneProfiles,
)
from .fakers import faker_for, weighted_choice
from .source import IDENTITY_COLUMN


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
    restates from its own columns is cut off (:func:`~.address_parts.address_body`),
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
    generator = faker_for(locale)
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
CITY_RESAMPLE_NORMALIZER = "city-population-weighted-v1"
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
    shape = weighted_choice(rng, IPV6_SHAPES)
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
    layout = weighted_choice(rng, ALPHANUMERIC_POSTCODE_LAYOUTS)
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


# --------------------------------------------------------------------------
# Which rewrites a subset's rows go through
# --------------------------------------------------------------------------

# Which subsets are rewritten before rendering, by the name the cache manifest
# records under ``row_normalizer``. The reader checks that name, so a cache
# built before a normalizer existed (or with a different one) is refused as
# stale for that subset only; the other subset's cache stays loadable.
#
# This registry is the per-subset rewrite alone. What the pool cache renders is
# `render_row_normalizer(subset)`: this rewrite plus the render-time chain the
# template build has always applied, so a cached row is byte for byte the
# profile prefix a document was trained against.
ROW_NORMALIZERS: dict[str, tuple[str, Callable[[Mapping[str, Any]], dict[str, Any]]]] = {
    "profiles": (CITY_RESAMPLE_NORMALIZER, resample_profile_city),
    "mockaroo_profiles": (CITY_RESAMPLE_NORMALIZER, resample_profile_city),
    # Generated rather than read off disk, and so never cached, but the
    # render-time chain falls back to this registry (`render_row_normalizer`)
    # and the generated rows need the same gazetteer cities the pool rows get.
    "anglophone_profiles": (CITY_RESAMPLE_NORMALIZER, resample_profile_city),
}


def row_normalizer_name(subset: str) -> str | None:
    entry = ROW_NORMALIZERS.get(subset)
    return None if entry is None else entry[0]


# Per-subset rewrites the *render* applies in place of `ROW_NORMALIZERS`, by
# the name the manifest records. The template build and the 10M pool cache
# both render through `render_row_normalizer`, so a cached pool row and the
# prefix a document was trained against are the same string.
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
        "row_normalizer": render_row_normalizer(ANGLOPHONE_SUBSET_NAME)[0],
    }


__all__ = [
    "ALPHANUMERIC_POSTCODE_LAYOUTS",
    "ALPHANUMERIC_POSTCODE_SHARE",
    "CITY_POPULATION_EXPONENT",
    "CITY_RESAMPLE_NORMALIZER",
    "CITY_RESAMPLE_SHARE",
    "GAZETTEER_LICENSE",
    "GAZETTEER_PATH",
    "GAZETTEER_SHA256",
    "GAZETTEER_SOURCE",
    "IPV6_RESERVED_PREFIXES",
    "IPV6_SHARE",
    "IPV6_SHAPES",
    "IP_VERSION_NORMALIZER",
    "POSTCODE_FORMAT_NORMALIZER",
    "POSTCODE_LETTERS",
    "RENDER_CHAIN_TAIL",
    "RENDER_ROW_NORMALIZERS",
    "ROW_NORMALIZERS",
    "STREET_LOCALES",
    "STREET_RESAMPLE_NORMALIZER",
    "anglophone_manifest",
    "gazetteer_path",
    "load_gazetteer",
    "mix_profile_ip_version",
    "mix_profile_postcode_format",
    "profile_seed",
    "render_row_normalizer",
    "resample_profile_city",
    "resample_profile_street",
    "row_normalizer_name",
]
