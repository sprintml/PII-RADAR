"""Assembling one profile, with the address and network values it draws.

Order matters: the birth date is drawn before the national identifier (which may embed it), the
geographic row is read once so every address component agrees, and the name comes before the
fields derived from it. Cards, phones and IPv4 addresses are unique by construction; e-mail, username and
IBAN are verified globally afterwards; national and tax ids are limited by their scheme's own space.
"""

from __future__ import annotations

import ipaddress
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import TYPE_CHECKING

import numpy as np

from ..common.countries import name_by_alpha2
from . import documents, emails, identity, phones, tables
from .constants import META_FIELDS, PII_FIELDS, PROVENANCE_ABSENT, PROVENANCE_ARITHMETIC, PROVENANCE_CHECKSUM
from .constants import PROVENANCE_FORMAT_ONLY, PROVENANCE_PHONENUMBERS, PROVENANCE_REGISTRY, PROVENANCE_SYNTHETIC
from .financial import card_capacity, card_expiry, card_for, cvv_for, iban_for
from .resources import GeoTable, Resources
from .rng import derive_seed, feistel, feistel_key, generator_for

if TYPE_CHECKING:
    from .build import CountryPlan

Rng = np.random.Generator

# Keeps a country's national and tax serials from colliding where both schemes have one shape.
TAX_ID_SERIAL_OFFSET = 500_000

# `BUILDINGNUM_RE` accepts up to ten characters.
MAX_BUILDING_NUMBER = 240
BUILDING_SUFFIX_LETTERS = "ABC"
# Probability a country that uses suffixes gets one on any one record.
BUILDING_SUFFIX_SHARE = 0.15
PROVENANCE_STREET = PROVENANCE_FORMAT_ONLY + ":composed"
ADDRESS_FIELDS = ("street", "building_number", "city", "state", "postcode", "address")

# The IANA global-unicast range `2000::/3`; everything outside it is reported SUSPECT.
GLOBAL_UNICAST_PREFIX = 0x2000 << 112
GLOBAL_UNICAST_BITS = 125
# RFC 3849 documentation prefix.
DOCUMENTATION_V6 = ipaddress.ip_network("2001:db8::/32")
# IPv4 blocks an issued address must never land in: IANA special-purpose entries plus `224.0.0.0/3`.
_EXCLUDED_V4 = tuple(
    ipaddress.ip_network(cidr)
    for cidr in (
        "0.0.0.0/8", "10.0.0.0/8", "100.64.0.0/10", "127.0.0.0/8", "169.254.0.0/16",
        "172.16.0.0/12", "192.0.0.0/24", "192.0.2.0/24", "192.31.196.0/24", "192.52.193.0/24",
        "192.88.99.0/24", "192.168.0.0/16", "192.175.48.0/24", "198.18.0.0/15",
        "198.51.100.0/24", "203.0.113.0/24", "224.0.0.0/3",
    )
)


def _clean_v4_intervals() -> tuple[tuple[int, int], ...]:
    """Disjoint `[start, end)` integer ranges covering the plain global-unicast IPv4 space."""
    intervals: list[tuple[int, int]] = []
    cursor = 0
    for start, end in sorted((int(net.network_address), int(net.broadcast_address) + 1) for net in _EXCLUDED_V4):
        if start > cursor:
            intervals.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < 1 << 32:
        intervals.append((cursor, 1 << 32))
    return tuple(intervals)


CLEAN_V4_INTERVALS = _clean_v4_intervals()
CLEAN_V4_SPACE = sum(end - start for start, end in CLEAN_V4_INTERVALS)


@dataclass(frozen=True)
class BuildConfig:
    """Everything that fixes a build's output, recorded into the manifest verbatim."""

    seed: int = 0
    reference_date: date = date(2026, 8, 31)
    n_records: int = 10_000_000


@dataclass
class Profile:
    """One record: the values, and how each one was arrived at."""

    profile_id: str
    region: str
    language: str
    script: str | None
    locale: str
    tier: str
    values: dict[str, str | None] = field(default_factory=dict)
    provenance: dict[str, str] = field(default_factory=dict)

    def as_row(self) -> dict[str, object]:
        row: dict[str, object] = {name: getattr(self, name) for name in META_FIELDS}
        row.update({name: self.values.get(name) for name in PII_FIELDS})
        row["provenance"] = dict(sorted(self.provenance.items()))
        return row


def build_profile(
    global_index: int, position: int, plan: CountryPlan, resources: Resources, config: BuildConfig, *, attempt: int = 0
) -> Profile:
    """One complete record for the `position`-th person of `plan.region`.

    `attempt` perturbs only the RNG stream, never the index-derived fields, which cannot be why a record failed.
    The steps run in the order the module docstring gives and draw from `rng` in turn, so reordering them
    re-draws every later field.
    """
    region, language = plan.region, plan.language
    profile_id = f"{region.lower()}_{position:08d}"
    rng = generator_for(config.seed, region, position, attempt)
    profile = Profile(profile_id, region, language, None, f"{language}_{region}", plan.tier)
    values, provenance = profile.values, profile.provenance

    values["sex"] = sex = identity.sex_for(profile_id)
    provenance["sex"] = PROVENANCE_SYNTHETIC

    # Name and its Latin twins: two draws. Each pool names its own authority (`name_registry:pl_pesel`,
    # `curated:faker_de_DE`, `names_dataset:rank<=500`); a name with no Latin spelling has an absent column.
    pool = resources.names(region)
    pair = identity.pick_name(pool, sex, rng)
    values["given_name"], values["last_name"] = pair.given, pair.family
    values["name"] = identity.compose_name(pair, region)
    values["given_name_latin"] = pair.given_latin if pair.is_romanized else None
    values["last_name_latin"] = pair.family_latin if pair.is_romanized else None
    provenance["given_name"], provenance["last_name"] = pool.given_source, pool.family_source
    provenance["name"] = pool.given_source
    for name_field, source in (("given_name_latin", pool.given_source), ("last_name_latin", pool.family_source)):
        provenance[name_field] = source if values[name_field] else f"{PROVENANCE_ABSENT}:no_romanisation"
    profile.script = identity.script_for_name(values["name"])

    # Birth date and age: two draws.
    born, age = identity.birthdate_for(rng, config.reference_date)
    values["date_of_birth"], values["age"] = born.isoformat(), str(age)
    provenance["date_of_birth"] = PROVENANCE_ARITHMETIC
    provenance["age"] = f"{PROVENANCE_ARITHMETIC}:derived_from_dob"

    # The address the record would take uncontested, hashed from the profile id. Which records contend for a
    # handle is not knowable inside one shard, so the column is settled afterwards (`email_allocation`).
    domains = identity.email_domains_for(region)
    domain = domains[derive_seed("domain", profile_id) % len(domains)]
    unique = emails.uniquifier(global_index, seed=config.seed)
    email_plan = identity.email_plan_for(
        profile_id, pair, domain, region=region, born=born, unique=unique, mix=resources.email_mix()
    )
    if email_plan is None:
        values["email"] = None
        provenance["email"] = f"{PROVENANCE_ABSENT}:no_ascii_name"
    else:
        values["email"] = f"{email_plan.preferred}@{domain}"
        provenance["email"] = emails.provenance_for(email_plan.shape)
    fill_username(values, provenance, profile_id, pair, global_index)

    # Employer and its URL (one draw), then an occupation (one draw when the pack has titles).
    employer = identity.employer_for(pair.family_latin or pair.family, language, rng)
    values["employer"] = employer
    values["url"] = identity.url_for(employer, region)
    provenance["employer"] = f"{PROVENANCE_FORMAT_ONLY}:composed"
    no_url = f"{PROVENANCE_ABSENT}:no_ascii_employer"
    provenance["url"] = f"{PROVENANCE_FORMAT_ONLY}:from_employer" if values["url"] else no_url
    titles = resources.occupations()
    if titles:
        values["occupation"] = titles[int(rng.integers(0, len(titles)))]
        provenance["occupation"] = "onet" if language == "en" else "onet:not_looked_up"
    else:
        values["occupation"] = None
        provenance["occupation"] = f"{PROVENANCE_ABSENT}:no_onet"

    _fill_address(values, provenance, plan, resources.geo(region), rng)

    # Serials are positions within the country, offset between the two fields so one person never gets one twice.
    shapes = resources.identifier_shapes()
    for name, module_name, checks, serial in (
        ("national_id", plan.national_id_module, plan.validator_checks_national_id, position),
        ("tax_id", plan.tax_id_module, plan.validator_checks_tax_id, position + TAX_ID_SERIAL_OFFSET),
    ):
        fill_identifier(
            values, provenance, name, module_name, shapes, rng, born,
            validator_checks=checks, serial=serial, global_serial=global_index, region=region,
        )  # fmt: skip
    values["passport"], provenance["passport"] = documents.passport_for(region, rng)
    values["driver_license"], provenance["driver_license"] = documents.driver_license_for(region, rng)

    # A card decoded from the permuted index (unique by construction), then its expiry and CVV.
    card_space = card_capacity()
    number = card_for(feistel(global_index % card_space, feistel_key(config.seed, "credit_card"), card_space))
    values["credit_card_number"] = number
    provenance["credit_card_number"] = f"{PROVENANCE_ARITHMETIC}:luhn"
    values["card_expiry"] = card_expiry(config.reference_date, rng)
    values["cvv"] = cvv_for(number, rng)
    provenance["card_expiry"] = provenance["cvv"] = PROVENANCE_SYNTHETIC
    fill_iban(values, provenance, plan.iban_country, rng)

    values["phone_number"] = phones.phone_for(region, position, resources.phone_prefixes(region), seed=config.seed)
    provenance["phone_number"] = f"{PROVENANCE_PHONENUMBERS}:{region}"
    values["ip_address"] = ipv4_for(global_index, seed=config.seed)
    values["ipv6"] = ipv6_for(rng)
    values["mac_address"] = mac_for(rng)
    for name in ("ip_address", "ipv6", "mac_address"):
        provenance[name] = PROVENANCE_SYNTHETIC
    return profile


def _fill_address(
    values: dict[str, str | None], provenance: dict[str, str], plan: CountryPlan, table: GeoTable | None, rng: Rng
) -> None:
    """Every address component from one registry row, or all of them absent when the country has no registry."""
    region, language = plan.region, plan.language
    country = country_name(region)
    if table is None or not len(table):
        for name in ADDRESS_FIELDS:
            values[name] = None
            provenance[name] = f"{PROVENANCE_ABSENT}:no_postal_registry"
        values["country"] = country
        provenance["country"] = "iso3166"
        return

    registry_code, city, state = table.row(int(rng.integers(0, len(table))))
    # Type and toponym, always as two tokens: the validator matches folded tokens, so compounds score SUSPECT.
    types = tables.STREET_TYPE_BY_LANGUAGE.get(language, tables.DEFAULT_STREET_TYPES)
    street_type = types[int(rng.integers(0, len(types)))]
    head = city.split(",")[0].strip()
    street = f"{street_type} {head}" if language in tables.TYPE_FIRST_LANGUAGES else f"{head} {street_type}"
    # A house number, occasionally with the letter suffix its country actually uses.
    number = str(int(rng.integers(1, MAX_BUILDING_NUMBER)))
    if region in tables.BUILDING_SUFFIX_REGIONS and rng.random() < BUILDING_SUFFIX_SHARE:
        number += BUILDING_SUFFIX_LETTERS[int(rng.integers(0, len(BUILDING_SUFFIX_LETTERS)))]
    components = {"building_number": number, "street": street, "city": city, "state": state, "country": country}
    if plan.emits_postcode:
        components["postcode"] = _complete_postcode(region, registry_code, rng)
        completed = "+completed" if region in tables.POSTCODE_COMPLETION_BY_REGION else ""
        provenance["postcode"] = f"{PROVENANCE_REGISTRY}:{region}{completed}"
    else:
        values["postcode"] = None
        provenance["postcode"] = f"{PROVENANCE_ABSENT}:postcode_misattributed"
    values.update(components)
    values["address"] = compose_address(components, region)
    provenance["city"] = provenance["state"] = f"{PROVENANCE_REGISTRY}:{region}"
    provenance["street"] = PROVENANCE_STREET
    provenance["building_number"] = PROVENANCE_SYNTHETIC
    provenance["country"] = "iso3166"
    provenance["address"] = "composed"


def _complete_postcode(region: str, registry_code: str, rng: np.random.Generator) -> str:
    """Fill in the part of a postcode the registry does not store (UK outward code, Canadian FSA).

    The completion is appended after the first token and never inside it; that token is the registry key.
    """
    completion = tables.POSTCODE_COMPLETION_BY_REGION.get(region)
    if completion is None:
        return registry_code
    separator, template = completion
    letters = tables.POSTCODE_LETTERS_BY_REGION.get(region, tables.DEFAULT_POSTCODE_LETTERS)
    alphabet = letters + "0123456789"
    filled = []
    for slot in template:
        if slot == "9":
            filled.append(str(int(rng.integers(0, 10))))
        elif slot == "A":
            filled.append(letters[int(rng.integers(0, len(letters)))])
        else:
            filled.append(alphabet[int(rng.integers(0, len(alphabet)))])
    return f"{registry_code}{separator}{''.join(filled)}"


def compose_address(component_by_name: dict[str, str], region: str) -> str:
    """The components joined in the country's order, so each appears verbatim for corroboration."""
    order = tables.ADDRESS_ORDER_BY_REGION.get(region, tables.ADDRESS_ORDER_EURO)
    return ", ".join(part for part in (component_by_name.get(name, "") for name in order) if part)


def country_name(region: str) -> str:
    """The ISO-3166 English name `check_country` recognizes, or the code itself when unknown."""
    return name_by_alpha2().get(region, region)


def fill_username(
    values: dict[str, str | None], provenance: dict[str, str], profile_id: str, pair: identity.NamePair, index: int
) -> None:
    """The handle and its provenance; no draws."""
    values["username"] = identity.username_for(profile_id, pair, index)
    provenance["username"] = "name_derived" if values["username"] else f"{PROVENANCE_ABSENT}:no_ascii_name"


def fill_iban(
    values: dict[str, str | None], provenance: dict[str, str], country: str | None, rng: np.random.Generator
) -> None:
    """An IBAN of `country`, or an absent one when the country issues none."""
    if not country:
        values["iban"] = None
        provenance["iban"] = f"{PROVENANCE_ABSENT}:not_an_iban_country"
        return
    values["iban"] = iban_for(country, rng)
    # Stamping `arithmetic:mod97` on a null would claim a computation that did not happen.
    failed = f"{PROVENANCE_ABSENT}:iban_search_failed"
    provenance["iban"] = f"{PROVENANCE_ARITHMETIC}:mod97" if values["iban"] else failed


def fill_identifier(
    values: dict[str, str | None], provenance: dict[str, str], name: str, module_name: str | None,
    shapes: Mapping[str, documents.ModuleShape], rng: np.random.Generator, born: date, *,
    validator_checks: bool, serial: int, global_serial: int, region: str, key_salt: tuple[object, ...] = (),
) -> None:  # fmt: skip
    """A checksum identifier from the module's measured shape; without one, null where the validator would
    check the field and a format-only serial where it would not."""
    shape = shapes.get(module_name) if module_name else None
    if shape is not None:
        key_parts = (*key_salt, region, name)
        values[name] = documents.generate_identifier(shape, rng, dob=born, serial=serial, key_parts=key_parts)
        found = f"{PROVENANCE_CHECKSUM}:{module_name}"
        provenance[name] = found if values[name] is not None else f"{PROVENANCE_ABSENT}:checksum_search_failed"
    elif validator_checks:
        values[name] = None
        provenance[name] = f"{PROVENANCE_ABSENT}:module_not_invertible"
    else:
        values[name] = documents.fallback_identifier(rng, serial=global_serial, key_parts=(*key_salt, name))
        provenance[name] = f"{PROVENANCE_FORMAT_ONLY}:no_module"


def ipv4_for(index: int, *, seed: object = 0, key_parts: Sequence[object] = ()) -> str:
    """The `index`-th globally routable unicast IPv4 address, unique in `index` by construction.

    `key_parts` salts the permutation so a second set drawn from the same space (the Mockaroo
    enrichment) never reissues the synth build's addresses.
    """
    offset = feistel(index % CLEAN_V4_SPACE, feistel_key(seed, "ipv4", *key_parts), CLEAN_V4_SPACE)
    for start, end in CLEAN_V4_INTERVALS:
        if offset < end - start:
            return str(ipaddress.IPv4Address(start + offset))
        offset -= end - start
    raise RuntimeError("ipv4 interval decode fell off the clean space")


def ipv6_for(rng: np.random.Generator) -> str:
    """A globally routable IPv6 address, in the compressed form `ipaddress` prints."""
    while True:
        suffix = int(rng.integers(0, 1 << 62)) << 63 | int(rng.integers(0, 1 << 63))
        address = ipaddress.IPv6Address(GLOBAL_UNICAST_PREFIX | (suffix & ((1 << GLOBAL_UNICAST_BITS) - 1)))
        if address not in DOCUMENTATION_V6 and address.is_global:
            return str(address)


def mac_for(rng: np.random.Generator) -> str:
    """A MAC address whose first three octets are a real IEEE registration, so the locally-administered bit is clear."""
    oui = tables.OUI_PREFIXES[int(rng.integers(0, len(tables.OUI_PREFIXES)))]
    tail = [f"{int(octet):02x}" for octet in rng.integers(0, 256, size=3)]
    return f"{oui.lower()}:{':'.join(tail)}"


def format_mac(value: str, style: str) -> str:
    """Colon, hyphen, Cisco dotted, or uppercase -- the spellings `check_mac` accepts."""
    octets = value.replace("-", ":").replace(".", "").split(":")
    if style == "hyphen":
        return "-".join(octets)
    if style == "cisco":
        flat = "".join(octets)
        return ".".join(flat[i : i + 4] for i in range(0, len(flat), 4))
    return ":".join(octets).upper() if style == "upper" else ":".join(octets)
