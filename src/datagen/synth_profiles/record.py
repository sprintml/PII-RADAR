"""Assembling one profile.

Order matters: the birth date is drawn before the national identifier (which may embed it), the
geographic row is read once so every address component agrees, and the name comes before the
fields derived from it. Cards and phones are unique by construction; e-mail, username and IBAN are
verified globally afterwards; national and tax ids are limited by their scheme's own space.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date

import numpy as np

from ..common.countries import name_by_alpha2
from . import documents, emails, geo, identifiers, identity, network, phones
from .constants import (
    PII_FIELDS,
    PROVENANCE_ABSENT,
    PROVENANCE_ARITHMETIC,
    PROVENANCE_CHECKSUM,
    PROVENANCE_FORMAT_ONLY,
    PROVENANCE_PHONENUMBERS,
    PROVENANCE_REGISTRY,
    PROVENANCE_SYNTHETIC,
)
from .countries import CountryPlan
from .financial import card_capacity, card_expiry, card_for, cvv_for, iban_for
from .resources import GeoTable, NamePool, Resources
from .rng import derive_seed, feistel, feistel_key, generator_for

# Keeps a country's national and tax serials from colliding where both schemes have one shape.
TAX_ID_SERIAL_OFFSET = 500_000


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
        row: dict[str, object] = {
            "profile_id": self.profile_id,
            "region": self.region,
            "language": self.language,
            "script": self.script,
            "locale": self.locale,
            "tier": self.tier,
        }
        row.update({name: self.values.get(name) for name in PII_FIELDS})
        row["provenance"] = dict(sorted(self.provenance.items()))
        return row


def profile_id_for(region: str, position: int) -> str:
    return f"{region.lower()}_{position:08d}"


def _permute(value: int, domain: int, *key_parts: object) -> int:
    """Scatter an index inside a domain, so nothing downstream looks sequential."""
    if domain <= 1:
        return 0
    return feistel(value % domain, feistel_key(*key_parts), domain)


def build_profile(
    global_index: int,
    position: int,
    plan: CountryPlan,
    resources: Resources,
    config: BuildConfig,
    *,
    attempt: int = 0,
) -> Profile:
    """One complete record for the `position`-th person of `plan.region`.

    `attempt` perturbs only the RNG stream, never the index-derived fields, which cannot be why a record failed.
    The steps below run in the order the module docstring gives and each draws from `rng` in turn, so
    reordering them re-draws every later field.
    """
    region = plan.region
    profile_id = profile_id_for(region, position)
    rng = generator_for(config.seed, region, position, attempt)

    profile = Profile(
        profile_id=profile_id,
        region=region,
        language=plan.language,
        script=None,
        locale=f"{plan.language}_{region}",
        tier=plan.tier,
    )
    values, provenance = profile.values, profile.provenance

    sex = identity.sex_for(profile_id)
    values["sex"] = sex
    provenance["sex"] = PROVENANCE_SYNTHETIC

    pair = _fill_name(values, provenance, resources.names(region), sex, region, rng)
    profile.script = identity.script_for_name(values["name"])
    born = _fill_birth(values, provenance, config.reference_date, rng)
    _fill_email(
        values,
        provenance,
        profile_id,
        pair,
        born,
        region=region,
        unique=emails.uniquifier(global_index, seed=config.seed),
        mix=resources.email_mix(),
    )
    fill_username(values, provenance, profile_id, pair, global_index)
    _fill_work(values, provenance, pair, plan, resources.occupations(), rng)
    _fill_address(values, provenance, plan, resources.geo(region), rng)
    _fill_documents(
        values,
        provenance,
        plan,
        resources.identifier_shapes(),
        rng,
        born,
        position=position,
        global_index=global_index,
    )
    _fill_card(values, provenance, global_index, config, rng)
    fill_iban(values, provenance, plan.iban_country, rng)

    prefixes = resources.phone_prefixes(region)
    values["phone_number"] = phones.phone_for(
        region, position, prefixes, seed=config.seed
    )
    provenance["phone_number"] = f"{PROVENANCE_PHONENUMBERS}:{region}"

    values["ip_address"] = network.ipv4_for(global_index, seed=config.seed)
    values["ipv6"] = network.ipv6_for(rng)
    values["mac_address"] = network.mac_for(rng)
    for name in ("ip_address", "ipv6", "mac_address"):
        provenance[name] = PROVENANCE_SYNTHETIC

    return profile


def _fill_name(
    values: dict[str, str | None],
    provenance: dict[str, str],
    pool: NamePool,
    sex: str,
    region: str,
    rng: np.random.Generator,
) -> identity.NamePair:
    """The name columns and their Latin twins; two draws."""
    pair = identity.pick_name(pool, sex, rng)
    values["given_name"], values["last_name"] = pair.given, pair.family
    values["name"] = identity.compose_name(pair, region)
    values["given_name_latin"] = pair.given_latin if pair.is_romanized else None
    values["last_name_latin"] = pair.family_latin if pair.is_romanized else None
    # Each pool names its own authority (`name_registry:pl_pesel`, `curated:faker_de_DE`, `names_dataset:rank<=500`).
    provenance["given_name"] = pool.given_source
    provenance["last_name"] = pool.family_source
    provenance["name"] = pool.given_source
    # A name with no Latin spelling has an absent column, not a fabricated one.
    for name_field, source in (("given_name_latin", pool.given_source), ("last_name_latin", pool.family_source)):
        provenance[name_field] = source if values[name_field] else f"{PROVENANCE_ABSENT}:no_romanisation"
    return pair


def _fill_birth(
    values: dict[str, str | None], provenance: dict[str, str], reference: date, rng: np.random.Generator
) -> date:
    """Birth date and age; two draws. Returns the birth date the identifiers may embed."""
    born, age = identity.birthdate_for(rng, reference)
    values["date_of_birth"] = born.isoformat()
    values["age"] = str(age)
    provenance["date_of_birth"] = PROVENANCE_ARITHMETIC
    provenance["age"] = f"{PROVENANCE_ARITHMETIC}:derived_from_dob"
    return born


def _fill_email(
    values: dict[str, str | None],
    provenance: dict[str, str],
    profile_id: str,
    pair: identity.NamePair,
    born: date,
    *,
    region: str,
    unique: int,
    mix: emails.EmailMix,
) -> None:
    """The address the record would take uncontested; no draws, everything is hashed from the profile id."""
    domains = identity.email_domains_for(region)
    domain = domains[derive_seed("domain", profile_id) % len(domains)]
    # Which records contend for a handle is not knowable inside one shard, so the column is settled afterwards.
    email_plan = identity.email_plan_for(
        profile_id, pair, domain, region=region, born=born, unique=unique, mix=mix
    )
    if email_plan is None:
        values["email"] = None
        provenance["email"] = f"{PROVENANCE_ABSENT}:no_ascii_name"
    else:
        values["email"] = f"{email_plan.preferred}@{domain}"
        provenance["email"] = emails.provenance_for(email_plan.shape)


def fill_username(
    values: dict[str, str | None],
    provenance: dict[str, str],
    profile_id: str,
    pair: identity.NamePair,
    index: int,
) -> None:
    """The handle and its provenance; no draws."""
    username = identity.username_for(profile_id, pair, index)
    values["username"] = username
    provenance["username"] = (
        "name_derived" if username else f"{PROVENANCE_ABSENT}:no_ascii_name"
    )


def _fill_work(
    values: dict[str, str | None],
    provenance: dict[str, str],
    pair: identity.NamePair,
    plan: CountryPlan,
    titles: Sequence[str],
    rng: np.random.Generator,
) -> None:
    """Employer and its URL (one draw), then an occupation (one draw when the pack has titles)."""
    employer = identity.employer_for(
        pair.family_latin or pair.family, plan.language, rng
    )
    values["employer"] = employer
    values["url"] = identity.url_for(employer, plan.region)
    provenance["employer"] = f"{PROVENANCE_FORMAT_ONLY}:composed"
    provenance["url"] = (
        f"{PROVENANCE_FORMAT_ONLY}:from_employer"
        if values["url"]
        else f"{PROVENANCE_ABSENT}:no_ascii_employer"
    )

    if titles:
        values["occupation"] = titles[int(rng.integers(0, len(titles)))]
        provenance["occupation"] = (
            "onet" if plan.language == "en" else "onet:not_looked_up"
        )
    else:
        values["occupation"] = None
        provenance["occupation"] = f"{PROVENANCE_ABSENT}:no_onet"


def _fill_address(
    values: dict[str, str | None],
    provenance: dict[str, str],
    plan: CountryPlan,
    table: GeoTable | None,
    rng: np.random.Generator,
) -> None:
    """Every address component from one registry row, or all of them absent when the country has no registry."""
    region = plan.region
    if table is None or not len(table):
        for name in (
            "street",
            "building_number",
            "city",
            "state",
            "postcode",
            "address",
        ):
            values[name] = None
            provenance[name] = f"{PROVENANCE_ABSENT}:no_postal_registry"
        values["country"] = country_name(region)
        provenance["country"] = "iso3166"
        return

    row_index = int(rng.integers(0, len(table)))
    registry_code, city, state = table.row(row_index)
    street = geo.compose_street(city, plan.language, rng)
    components = {
        "building_number": geo.building_number(region, rng),
        "street": street,
        "city": city,
        "state": state,
        "country": country_name(region),
    }
    if plan.emits_postcode:
        components["postcode"] = geo.complete_postcode(region, registry_code, rng)
        provenance["postcode"] = geo.provenance_for_postcode(region)
    else:
        values["postcode"] = None
        provenance["postcode"] = f"{PROVENANCE_ABSENT}:postcode_misattributed"
    values.update(components)
    values["address"] = geo.compose_address(components, region)
    provenance["city"] = f"{PROVENANCE_REGISTRY}:{region}"
    provenance["state"] = f"{PROVENANCE_REGISTRY}:{region}"
    provenance["street"] = geo.PROVENANCE_STREET
    provenance["building_number"] = PROVENANCE_SYNTHETIC
    provenance["country"] = "iso3166"
    provenance["address"] = "composed"


def _fill_documents(
    values: dict[str, str | None],
    provenance: dict[str, str],
    plan: CountryPlan,
    shapes: Mapping[str, identifiers.ModuleShape],
    rng: np.random.Generator,
    born: date,
    *,
    position: int,
    global_index: int,
) -> None:
    """National and tax identifiers, then passport and driving license."""
    region = plan.region
    # Serials are positions within the country, offset between the two fields so one person never gets one twice.
    fill_identifier(
        values,
        provenance,
        "national_id",
        plan.national_id_module,
        shapes,
        rng,
        born,
        validator_checks=plan.validator_checks_national_id,
        serial=position,
        global_serial=global_index,
        region=region,
    )
    fill_identifier(
        values,
        provenance,
        "tax_id",
        plan.tax_id_module,
        shapes,
        rng,
        born,
        validator_checks=plan.validator_checks_tax_id,
        serial=position + TAX_ID_SERIAL_OFFSET,
        global_serial=global_index,
        region=region,
    )

    passport, passport_source = documents.passport_for(region, rng)
    values["passport"], provenance["passport"] = passport, passport_source
    driver_license, driver_license_source = documents.driver_license_for(region, rng)
    values["driver_license"], provenance["driver_license"] = driver_license, driver_license_source


def _fill_card(
    values: dict[str, str | None],
    provenance: dict[str, str],
    global_index: int,
    config: BuildConfig,
    rng: np.random.Generator,
) -> None:
    """A card decoded from the permuted index (unique by construction), then its expiry and CVV."""
    card_index = _permute(global_index, card_capacity(), config.seed, "credit_card")
    number = card_for(card_index)
    values["credit_card_number"] = number
    provenance["credit_card_number"] = f"{PROVENANCE_ARITHMETIC}:luhn"
    values["card_expiry"] = card_expiry(config.reference_date, rng)
    provenance["card_expiry"] = PROVENANCE_SYNTHETIC
    values["cvv"] = cvv_for(number, rng)
    provenance["cvv"] = PROVENANCE_SYNTHETIC


def fill_iban(
    values: dict[str, str | None],
    provenance: dict[str, str],
    country: str | None,
    rng: np.random.Generator,
) -> None:
    """An IBAN of `country`, or an absent one when the country issues none."""
    if country:
        values["iban"] = iban_for(country, rng)
        # Stamping `arithmetic:mod97` on a null would claim a computation that did not happen.
        provenance["iban"] = (
            f"{PROVENANCE_ARITHMETIC}:mod97"
            if values["iban"]
            else f"{PROVENANCE_ABSENT}:iban_search_failed"
        )
    else:
        values["iban"] = None
        provenance["iban"] = f"{PROVENANCE_ABSENT}:not_an_iban_country"


def fill_identifier(
    values: dict[str, str | None],
    provenance: dict[str, str],
    name: str,
    module_name: str | None,
    shapes: Mapping[str, identifiers.ModuleShape],
    rng: np.random.Generator,
    born: date,
    *,
    validator_checks: bool,
    serial: int,
    global_serial: int,
    region: str,
    key_salt: tuple[object, ...] = (),
) -> None:
    """A checksum identifier from the module's measured shape; without one, null where the validator would
    check the field and a format-only serial where it would not."""
    shape = shapes.get(module_name) if module_name else None
    if shape is not None:
        value = identifiers.generate_identifier(
            shape, rng, dob=born, serial=serial, key_parts=(*key_salt, region, name)
        )
        if value is not None:
            values[name] = value
            provenance[name] = f"{PROVENANCE_CHECKSUM}:{module_name}"
            return
        values[name] = None
        provenance[name] = f"{PROVENANCE_ABSENT}:checksum_search_failed"
        return
    if validator_checks:
        values[name] = None
        provenance[name] = f"{PROVENANCE_ABSENT}:module_not_invertible"
        return
    values[name] = identifiers.fallback_identifier(
        rng, serial=global_serial, key_parts=(*key_salt, name)
    )
    provenance[name] = f"{PROVENANCE_FORMAT_ONLY}:no_module"


def country_name(region: str) -> str:
    """The ISO-3166 English name `check_country` recognizes, or the code itself when unknown."""
    return name_by_alpha2().get(region, region)
