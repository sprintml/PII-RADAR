"""Driving the build: what each country supports and gets, one shard's work, the self-check gate, the worker pool.

A `CountryPlan` records which authorities apply to a country, so a record without a checksum module says so in
its provenance; tiers keep the training signal from being dominated by the tail. A shard owns a slice of the
global index and needs no state from any other shard: a global index resolves to `(country, position)` through
the frozen allocation alone. Every record is graded by the validator that will grade the finished set, and a
record with an INVALID span is rebuilt; after `MAX_REBUILD_ATTEMPTS` the offending fields are nulled and
counted, so a build never silently ships a defect or loops.
"""

from __future__ import annotations

import bisect
import math
import multiprocessing as mp
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from ..common.env import DATA_UNIVERSE
from ..pii_quality.adapters.base import RawDocument, RawSpan
from ..pii_quality.pipeline import validate_document
from ..pii_quality.regions import region_from_zipcode
from ..pii_quality.verdict import Status
from . import tables
from .constants import DATASET_ID, PII_FIELDS, SHARE_BY_TIER, TIER_A, TIER_A_MIN_POSTCODES, TIER_B
from .constants import TIER_B_MIN_POSTCODES, TIER_C
from .documents import generatable_modules, validator_checks
from .financial import bban_structures
from .phones import TAIL_SPACE
from .record import BuildConfig, Profile, build_profile
from .render import VARIANT_FIELDS, canonical_field, render_all
from .resources import GeoTable, Resources
from .rng import weighted_allocation
from .writer import ShardWriter

# Territories below this are excluded outright.
MIN_POPULATION_MILLIONS = 0.01
# How many of a country's postcodes to test for misattribution.
POSTCODE_ATTRIBUTION_SAMPLE = 8
MAX_REBUILD_ATTEMPTS = 3


@dataclass(frozen=True)
class CountryPlan:
    """Everything the generator needs to know about one country, decided once at prepare time."""

    region: str
    language: str
    n_phone_prefixes: int
    national_id_module: str | None
    tax_id_module: str | None
    # Whether the *validator* has a checksum module, which differs from whether we can generate one; where
    # it does and we cannot, the field must be null.
    validator_checks_national_id: bool
    validator_checks_tax_id: bool
    iban_country: str | None
    # False when the country's postcodes are shaped like another country's (Gibraltar's `GX11 1AA` is a UK
    # shape), so the validator would infer the wrong region from them.
    emits_postcode: bool
    tier: str


def _postcodes_are_attributable(region: str, geo: GeoTable | None) -> bool:
    """Whether `region_from_zipcode` would deduce this country from its own postcodes; if not, none are emitted."""
    if geo is None or not len(geo):
        return False
    step = max(1, len(geo) // POSTCODE_ATTRIBUTION_SAMPLE)
    for index in range(0, len(geo), step):
        deduced = region_from_zipcode([geo.row(index)[0]])
        if deduced is not None and deduced != region:
            return False
    return True


def build_country_plans(resources: Resources) -> dict[str, CountryPlan]:
    """One plan per country the pack can support (a name pool, verified phone prefixes, a real population)."""
    shapes = resources.identifier_shapes()
    iban_registry = bban_structures()
    capabilities = resources.capabilities()
    plans: dict[str, CountryPlan] = {}
    for region in sorted(capabilities):
        if not capabilities[region].get("names"):
            continue
        geo = resources.geo(region)
        n_postcodes = len(geo) if geo is not None else 0
        national, tax = generatable_modules(region, shapes)
        checks_national, checks_tax = validator_checks(region)
        iban_country = region if region in iban_registry else None
        # Verifiable geography plus at least one verifiable identifier earns Tier A; IBAN alone is not required.
        has_module = bool(national or tax)
        if n_postcodes >= TIER_A_MIN_POSTCODES and (has_module or iban_country is not None):
            tier = TIER_A
        elif n_postcodes >= TIER_B_MIN_POSTCODES or has_module or iban_country is not None:
            tier = TIER_B
        else:
            tier = TIER_C
        n_phone_prefixes = len(resources.phone_prefixes(region))
        millions = tables.POPULATION_MILLIONS_BY_REGION.get(region, tables.DEFAULT_POPULATION_MILLIONS)
        if n_phone_prefixes > 0 and millions >= MIN_POPULATION_MILLIONS:
            language = tables.LANGUAGE_BY_REGION.get(region, "en")
            emits_postcode = _postcodes_are_attributable(region, geo)
            plans[region] = CountryPlan(
                region, language, n_phone_prefixes, national, tax, checks_national, checks_tax, iban_country,
                emits_postcode, tier,
            )  # fmt: skip
    return plans


def _country_weight(region: str) -> float:
    """`log10(population)` floored at 1; linear or flat weights both leave a visible artifact in the country mix."""
    millions = tables.POPULATION_MILLIONS_BY_REGION.get(region, tables.DEFAULT_POPULATION_MILLIONS)
    return max(1.0, math.log10(max(millions, 0.01) * 1_000_000))


def allocate(plans: dict[str, CountryPlan], total: int, *, tier_shares: bool = True) -> dict[str, int]:
    """Records per country: tier shares first, then log-population weights inside each tier.

    A tier with no countries hands its share back, so the total is preserved; countries are then
    capped at phone capacity and the surplus redistributed among those with headroom. With
    `tier_shares` off only the log-population weights apply, the right mix when the build is restricted
    to a handful of countries and one of them would otherwise inherit a whole tier's share.
    """
    if tier_shares:
        by_tier: dict[str, list[CountryPlan]] = {TIER_A: [], TIER_B: [], TIER_C: []}
        for plan in plans.values():
            by_tier[plan.tier].append(plan)
        present = {tier: members for tier, members in by_tier.items() if members}
        tier_totals = weighted_allocation({tier: SHARE_BY_TIER[tier] for tier in present}, total)
    else:
        present = {TIER_A: list(plans.values())}
        tier_totals = {TIER_A: total}
    counts: dict[str, int] = {}
    for tier, members in present.items():
        weights = {plan.region: _country_weight(plan.region) for plan in members}
        counts.update(weighted_allocation(weights, tier_totals[tier]))

    # A country's capacity is the most records it can supply without repeating a phone number.
    capacity_by_region = {region: plan.n_phone_prefixes * TAIL_SPACE for region, plan in plans.items()}
    if sum(capacity_by_region.values()) < sum(counts.values()):
        raise ValueError("the requested record count exceeds the total phone capacity of all countries")
    fitted = dict(counts)
    # One pass more than there are countries: the last redistribution can be the one that fits.
    for _ in range(len(plans) + 1):
        surplus = 0
        for region, count in fitted.items():
            if count > capacity_by_region[region]:
                surplus += count - capacity_by_region[region]
                fitted[region] = capacity_by_region[region]
        if not surplus:
            return fitted
        room = {region: float(capacity_by_region[region] - count) for region, count in fitted.items()}
        headroom = {region: free for region, free in room.items() if free > 0}
        for region, extra in weighted_allocation(headroom, surplus).items():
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


@dataclass(frozen=True)
class Allocation:
    """The frozen country plan of a build: who gets how many records, and where."""

    plan_by_region: dict[str, CountryPlan]
    count_by_region: dict[str, int]
    regions_sorted: tuple[str, ...]
    starts: tuple[int, ...]

    @property
    def total(self) -> int:
        return sum(self.count_by_region.values())

    def locate(self, index: int) -> tuple[CountryPlan, int]:
        """The country a global index belongs to, and the position within it."""
        position = bisect.bisect_right(self.starts, index) - 1
        return self.plan_by_region[self.regions_sorted[position]], index - self.starts[position]


def plan_allocation(
    resources: Resources, total: int, *, regions: Iterable[str] | None = None, tier_shares: bool = True
) -> Allocation:
    """The frozen allocation; `regions` restricts the build to those countries (all usable ones by default)."""
    plan_by_region = build_country_plans(resources)
    if regions is not None:
        wanted = frozenset(regions)
        unknown = sorted(wanted - plan_by_region.keys())
        if unknown:
            raise ValueError(f"regions the pack cannot build: {' '.join(unknown)}")
        plan_by_region = {region: plan for region, plan in plan_by_region.items() if region in wanted}
    count_by_region = allocate(plan_by_region, total, tier_shares=tier_shares)
    offsets = offsets_for(count_by_region)
    regions_sorted = tuple(sorted(offsets))
    starts = tuple(offsets[region][0] for region in regions_sorted)
    return Allocation(plan_by_region, count_by_region, regions_sorted, starts)


@dataclass
class CheckOutcome:
    """What the gate found and what it did; `rendered` is the graded spelling, reused by the writer."""

    invalid_fields: tuple[str, ...] = ()
    nulled_fields: tuple[str, ...] = ()
    attempts: int = 1
    status_counts: dict[str, int] = field(default_factory=dict)
    rendered: Mapping[str, object] | None = None


def check(profile: Profile, *, reference_date: date, seed: object = 0) -> CheckOutcome:
    """Validate one record as the adapter would present it and report which of its fields, if any, are defective.

    The rendered values are graded, since grading the canonical form would grade a string the set does not
    contain; `region` and `locale` are stated because an inferred region caps a checksum failure at SUSPECT.
    """
    rendered = render_all(profile.values, profile_id=profile.profile_id, region=profile.region, seed=seed)
    spans = tuple(
        RawSpan(label=name, value=str(value)) for name in PII_FIELDS if (value := rendered.get(name)) not in (None, "")
    )
    document = RawDocument(
        dataset=DATASET_ID, record_id=profile.profile_id, spans=spans, text=None, language=profile.language,
        script=profile.script, region=profile.region, locale=profile.locale,
    )  # fmt: skip
    # The taxonomy key registered for this dataset in `pii_quality.taxonomy` is the dataset id.
    verdicts, _ = validate_document(document, taxonomy_key=DATASET_ID, reference_date=reference_date, run_sweep=False)
    counts: dict[str, int] = {}
    invalid: list[str] = []
    for verdict in verdicts:
        counts[verdict.status.value] = counts.get(verdict.status.value, 0) + 1
        if verdict.status is Status.INVALID:
            invalid.append(verdict.label)
    return CheckOutcome(invalid_fields=tuple(invalid), status_counts=counts, rendered=rendered)


def enforce(
    profile_factory: Callable[[int], Profile], *, reference_date: date, seed: object = 0
) -> tuple[Profile, CheckOutcome]:
    """Build, validate, and rebuild until the record is clean or its bad fields are retired.

    `profile_factory(attempt)` must return a fresh record for each attempt.
    """
    for attempt in range(MAX_REBUILD_ATTEMPTS):
        profile = profile_factory(attempt)
        outcome = check(profile, reference_date=reference_date, seed=seed)
        outcome.attempts = attempt + 1
        if not outcome.invalid_fields:
            return profile, outcome
    # Every attempt failed on the same fields, so the fields are retired rather than the record.
    for name in outcome.invalid_fields:
        profile.values[name] = None
        profile.provenance[name] = "absent:failed_self_check"
    final = check(profile, reference_date=reference_date, seed=seed)
    final.attempts = MAX_REBUILD_ATTEMPTS
    final.nulled_fields = outcome.invalid_fields
    return profile, final


@dataclass
class ShardStats:
    """What one or more shards produced, merged into the build manifest."""

    n_records: int = 0
    n_rebuilt: int = 0
    n_nulled_fields: Counter[str] = field(default_factory=Counter)
    status_counts: Counter[str] = field(default_factory=Counter)

    def merge(self, other: ShardStats) -> None:
        self.n_records += other.n_records
        self.n_rebuilt += other.n_rebuilt
        self.n_nulled_fields.update(other.n_nulled_fields)
        self.status_counts.update(other.status_counts)


def build_shard(
    out_dir: Path, shard_index: int, *, num_shards: int, allocation: Allocation, resources: Resources,
    config: BuildConfig, self_check: bool = True,
) -> ShardStats:  # fmt: skip
    """Generate, validate and write one shard.

    A shard owns the global indices `range(shard_index, total, num_shards)`, strided rather than blocked so every
    shard gets the same country mix; a record's content depends only on its global index and its position within
    its country, never on its shard.
    """
    if not 0 <= shard_index < num_shards:
        raise ValueError(f"shard {shard_index} outside 0..{num_shards - 1}")
    writer = ShardWriter(out_dir, shard_index, num_shards=num_shards)
    stats = ShardStats()
    for index in range(shard_index, allocation.total, num_shards):
        plan, position = allocation.locate(index)

        def factory(attempt: int) -> Profile:
            # Attempt 0 is the unretried record; later attempts draw fresh values, and the profile id never changes.
            return build_profile(index, position, plan, resources, config, attempt=attempt)

        if self_check:
            # The gate renders with the build seed, so the spelling it grades is the one written.
            profile, outcome = enforce(factory, reference_date=config.reference_date, seed=config.seed)
            rendered = outcome.rendered
            stats.n_rebuilt += outcome.attempts > 1
            stats.n_nulled_fields.update(outcome.nulled_fields)
            stats.status_counts.update(outcome.status_counts)
        else:
            profile = factory(0)
            rendered = render_all(profile.values, profile_id=profile.profile_id, region=plan.region, seed=config.seed)
        row = profile.as_row()
        row.update({name: rendered.get(name) for name in PII_FIELDS})  # type: ignore[union-attr]
        row.update({canonical_field(name): profile.values.get(name) for name in VARIANT_FIELDS})
        writer.add(row)
        stats.n_records += 1
    writer.close()
    return stats


def defect_density(status_counts: dict[str, int]) -> float:
    """INVALID over all spans."""
    total = sum(status_counts.values())
    return status_counts.get("invalid", 0) / total if total else 0.0


def manifest_for(
    config: BuildConfig, allocation: Allocation, stats: ShardStats, *, num_shards: int, pack_dir: Path,
    self_check: bool, tier_shares: bool = True,
) -> dict[str, object]:  # fmt: skip
    """Everything needed to reproduce or re-grade the build; card expiry and DOB/age are judged at `reference_date`."""
    return {
        "data_universe": DATA_UNIVERSE,
        "seed": config.seed,
        "reference_date": config.reference_date.isoformat(),
        "n_records": stats.n_records,
        "num_shards": num_shards,
        "pack_dir": str(pack_dir),
        "self_check": self_check,
        "n_regions": len(allocation.count_by_region),
        "n_rebuilt": stats.n_rebuilt,
        "nulled_fields": dict(sorted(stats.n_nulled_fields.items())),
        "status_counts": dict(sorted(stats.status_counts.items())),
        "defect_density": defect_density(stats.status_counts),
        "count_by_region": dict(sorted(allocation.count_by_region.items())),
        "tier_by_region": {r: p.tier for r, p in sorted(allocation.plan_by_region.items())},
        "regions": sorted(allocation.count_by_region),
        "tier_shares": tier_shares,
    }


# Set once in each worker, so the pack and the allocation are built per process rather than pickled.
_STATE: dict[str, object] = {}


def _init_worker(pack_dir: Path, config: BuildConfig, regions: tuple[str, ...] | None, tier_shares: bool) -> None:
    resources = Resources(pack_dir)
    allocation = plan_allocation(resources, config.n_records, regions=regions, tier_shares=tier_shares)
    _STATE.update(resources=resources, allocation=allocation, config=config)


def _build_one(args: tuple[Path, int, int, bool]) -> ShardStats:
    out_dir, shard_index, num_shards, self_check = args
    return build_shard(out_dir, shard_index, num_shards=num_shards, self_check=self_check, **_STATE)  # type: ignore


def build_shards(
    out_dir: Path, shards: Sequence[int], *, num_shards: int, pack_dir: Path, config: BuildConfig,
    regions: tuple[str, ...] | None, tier_shares: bool, self_check: bool, workers: int,
) -> ShardStats:  # fmt: skip
    """Build `shards` of a `num_shards` build, in-process for one worker, and return their merged stats."""
    jobs = [(out_dir, index, num_shards, self_check) for index in shards]
    init_args = (pack_dir, config, regions, tier_shares)
    total = ShardStats()
    if workers <= 1:
        _init_worker(*init_args)
        for job in jobs:
            total.merge(_build_one(job))
    else:
        with mp.Pool(workers, initializer=_init_worker, initargs=init_args) as pool:
            for stats in pool.imap_unordered(_build_one, jobs):
                total.merge(stats)
    return total
