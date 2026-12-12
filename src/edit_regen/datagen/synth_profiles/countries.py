"""What each country can support, and how much of the build it gets.

A `CountryPlan` records which authorities apply to a country, so a record without a checksum module
says so in its provenance. Tiers keep the training signal from being dominated by the tail.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..pii_quality.checks.geo import ZIP_PATTERN_BY_REGION
from ..pii_quality.checks.identifiers import (
    DRIVER_LICENSE_PATTERN_BY_REGION,
    PASSPORT_PATTERN_BY_REGION,
)
from ..pii_quality.taxonomy import Kind

from . import tables
from .constants import (
    SHARE_BY_TIER,
    TIER_A,
    TIER_A_MIN_POSTCODES,
    TIER_B,
    TIER_B_MIN_POSTCODES,
    TIER_C,
)
from .financial import bban_structures
from .identifiers import module_name_for, modules_for
from .phones import TAIL_SPACE
from .resources import Resources
from .rng import weighted_allocation

# Territories below this are excluded outright.
MIN_POPULATION_MILLIONS = 0.01


@dataclass(frozen=True)
class CountryPlan:
    """Everything the generator needs to know about one country, decided once at prepare time."""

    region: str
    language: str
    n_postcodes: int
    n_phone_prefixes: int
    name_pool_source: str
    has_zip_pattern: bool
    national_id_module: str | None
    tax_id_module: str | None
    # Whether the *validator* has a checksum module, which differs from whether we can generate one; where
    # it does and we cannot, the field must be null.
    validator_checks_national_id: bool
    validator_checks_tax_id: bool
    iban_country: str | None
    has_passport_pattern: bool
    has_license_pattern: bool
    # False when the country's postcodes are shaped like another country's (Gibraltar's `GX11 1AA` is a UK
    # shape), so the validator would infer the wrong region from them.
    emits_postcode: bool
    tier: str

    @property
    def is_usable(self) -> bool:
        """Whether this country can produce a record: it needs verified phone prefixes and a real population."""
        if self.n_phone_prefixes <= 0:
            return False
        millions = tables.POPULATION_MILLIONS_BY_REGION.get(
            self.region, tables.DEFAULT_POPULATION_MILLIONS
        )
        return millions >= MIN_POPULATION_MILLIONS

    @property
    def has_geography(self) -> bool:
        return self.n_postcodes > 0


def _tier_for(n_postcodes: int, has_module: bool, has_iban: bool) -> str:
    """Verifiable geography plus at least one verifiable identifier earns Tier A; IBAN alone is not required."""
    if n_postcodes >= TIER_A_MIN_POSTCODES and (has_module or has_iban):
        return TIER_A
    if n_postcodes >= TIER_B_MIN_POSTCODES or has_module or has_iban:
        return TIER_B
    return TIER_C


# How many of a country's postcodes to test for misattribution.
POSTCODE_ATTRIBUTION_SAMPLE = 8


def _postcodes_are_attributable(region: str, geo: object) -> bool:
    """Whether `region_from_zipcode` would deduce this country from its own postcodes; if not, none are emitted."""
    from ..pii_quality.regions import region_from_zipcode

    if geo is None or not len(geo):
        return False
    step = max(1, len(geo) // POSTCODE_ATTRIBUTION_SAMPLE)
    for index in range(0, len(geo), step):
        deduced = region_from_zipcode([geo.row(index)[0]])
        if deduced is not None and deduced != region:
            return False
    return True


def build_country_plans(resources: Resources) -> dict[str, CountryPlan]:
    """One plan per country the pack can support, keyed by ISO alpha-2."""
    shapes = resources.identifier_shapes()
    iban_registry = bban_structures()
    capabilities = resources.capabilities()

    plans: dict[str, CountryPlan] = {}
    for region in sorted(capabilities):
        # A country without a name pool cannot produce a record at all.
        if not capabilities[region].get("names"):
            continue
        geo = resources.geo(region)
        n_postcodes = len(geo) if geo is not None else 0
        prefixes = resources.phone_prefixes(region)
        national = module_name_for(Kind.NATIONAL_ID, region, shapes) or module_name_for(
            Kind.SSN, region, shapes
        )
        tax = module_name_for(Kind.TAX_ID, region, shapes)
        iban_country = region if region in iban_registry else None
        plan = CountryPlan(
            region=region,
            language=tables.LANGUAGE_BY_REGION.get(region, "en"),
            n_postcodes=n_postcodes,
            n_phone_prefixes=len(prefixes),
            name_pool_source=capabilities[region].get("name_source", "unknown"),
            has_zip_pattern=region in ZIP_PATTERN_BY_REGION,
            national_id_module=national,
            tax_id_module=tax,
            validator_checks_national_id=bool(
                modules_for(Kind.NATIONAL_ID, region) or modules_for(Kind.SSN, region)
            ),
            validator_checks_tax_id=bool(modules_for(Kind.TAX_ID, region)),
            iban_country=iban_country,
            has_passport_pattern=region in PASSPORT_PATTERN_BY_REGION,
            has_license_pattern=region in DRIVER_LICENSE_PATTERN_BY_REGION,
            emits_postcode=_postcodes_are_attributable(region, geo),
            tier=_tier_for(n_postcodes, bool(national or tax), iban_country is not None),
        )
        if plan.is_usable:
            plans[region] = plan
    return plans


def country_weight(plan: CountryPlan) -> float:
    """`log10(population)` floored at 1; linear or flat weights both leave a visible artifact in the country mix."""
    millions = tables.POPULATION_MILLIONS_BY_REGION.get(plan.region, tables.DEFAULT_POPULATION_MILLIONS)
    return max(1.0, math.log10(max(millions, 0.01) * 1_000_000))


def capacity_of(plan: CountryPlan) -> int:
    """The most records a country can supply without repeating a phone number; a hard ceiling on its allocation."""
    return plan.n_phone_prefixes * TAIL_SPACE


def allocate(plans: dict[str, CountryPlan], total: int, *, tier_shares: bool = True) -> dict[str, int]:
    """Records per country: tier shares first, then log-population weights inside each tier.

    A tier with no countries hands its share back, so the total is preserved; countries are then
    capped at phone capacity and the surplus redistributed among those with headroom. With
    `tier_shares` off the tiers are ignored and only the log-population weights apply, which is the
    right mix when the build is restricted to a handful of countries and one of them would
    otherwise inherit a whole tier's share.
    """
    by_tier: dict[str, list[CountryPlan]] = {TIER_A: [], TIER_B: [], TIER_C: []}
    for plan in plans.values():
        by_tier[plan.tier].append(plan)

    present = {tier: members for tier, members in by_tier.items() if members}
    if tier_shares:
        tier_weight = {tier: SHARE_BY_TIER[tier] for tier in present}
        tier_totals = weighted_allocation(tier_weight, total)
    else:
        present = {TIER_A: list(plans.values())}
        tier_totals = {TIER_A: total}

    counts: dict[str, int] = {}
    for tier, members in present.items():
        weights = {plan.region: country_weight(plan) for plan in members}
        counts.update(weighted_allocation(weights, tier_totals[tier]))
    return _fit_to_capacity(counts, plans)


def _fit_to_capacity(counts: dict[str, int], plans: dict[str, CountryPlan]) -> dict[str, int]:
    """Clamp every country to its capacity and give the surplus to those with room left."""
    capacity_by_region = {region: capacity_of(plan) for region, plan in plans.items()}
    if sum(capacity_by_region.values()) < sum(counts.values()):
        raise ValueError("the requested record count exceeds the total phone capacity of all countries")

    fitted = dict(counts)
    # One pass more than there are countries: the last redistribution can be the one that fits.
    for _ in range(len(plans) + 1):
        surplus = 0
        for region, count in fitted.items():
            ceiling = capacity_by_region[region]
            if count > ceiling:
                surplus += count - ceiling
                fitted[region] = ceiling
        if not surplus:
            return fitted
        headroom = {
            region: capacity_by_region[region] - fitted[region]
            for region in fitted
            if capacity_by_region[region] > fitted[region]
        }
        for region, extra in weighted_allocation(
            {region: float(room) for region, room in headroom.items()}, surplus
        ).items():
            fitted[region] += extra
    raise ValueError("capacity redistribution did not converge")


def offsets_for(counts: dict[str, int]) -> dict[str, tuple[int, int]]:
    """`region -> (start, count)` over the global index space, contiguous in sorted-region order."""
    offsets: dict[str, tuple[int, int]] = {}
    cursor = 0
    for region in sorted(counts):
        offsets[region] = (cursor, counts[region])
        cursor += counts[region]
    return offsets


def plans_as_dict(plans: dict[str, CountryPlan]) -> dict[str, dict[str, object]]:
    return {
        region: {
            "language": plan.language,
            "n_postcodes": plan.n_postcodes,
            "n_phone_prefixes": plan.n_phone_prefixes,
            "name_pool_source": plan.name_pool_source,
            "has_zip_pattern": plan.has_zip_pattern,
            "national_id_module": plan.national_id_module,
            "tax_id_module": plan.tax_id_module,
            "iban_country": plan.iban_country,
            "has_passport_pattern": plan.has_passport_pattern,
            "has_license_pattern": plan.has_license_pattern,
            "emits_postcode": plan.emits_postcode,
            "tier": plan.tier,
        }
        for region, plan in sorted(plans.items())
    }

