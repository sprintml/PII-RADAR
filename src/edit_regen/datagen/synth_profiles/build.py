"""Driving the build: shard planning, one shard's work, the worker pool over shards, and the manifest.

A shard owns a slice of the global index and needs no state from any other shard: a global index
resolves to `(country, position)` through the frozen allocation table alone.
"""

from __future__ import annotations

import bisect
import multiprocessing as mp
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from ..common.env import DATA_UNIVERSE

from .constants import PII_FIELDS
from .countries import CountryPlan, allocate, build_country_plans, offsets_for
from .record import BuildConfig, Profile, build_profile
from .render import VARIANT_FIELDS, canonical_field, render_all
from .resources import Resources
from .selfcheck import CheckOutcome, enforce
from .writer import ShardStats, ShardWriter


@dataclass(frozen=True)
class Allocation:
    """The frozen country plan of a build: who gets how many records, and where."""

    plan_by_region: dict[str, CountryPlan]
    count_by_region: dict[str, int]
    offset_by_region: dict[str, tuple[int, int]]
    regions_sorted: tuple[str, ...]
    starts: tuple[int, ...]

    @property
    def total(self) -> int:
        return sum(self.count_by_region.values())

    def locate(self, index: int) -> tuple[CountryPlan, int]:
        """The country a global index belongs to, and the position within it."""
        position = bisect.bisect_right(self.starts, index) - 1
        region = self.regions_sorted[position]
        start, _count = self.offset_by_region[region]
        return self.plan_by_region[region], index - start


def plan_allocation(
    resources: Resources,
    total: int,
    *,
    regions: Iterable[str] | None = None,
    tier_shares: bool = True,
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
    offset_by_region = offsets_for(count_by_region)
    regions_sorted = tuple(sorted(offset_by_region))
    return Allocation(
        plan_by_region=plan_by_region,
        count_by_region=count_by_region,
        offset_by_region=offset_by_region,
        regions_sorted=regions_sorted,
        starts=tuple(offset_by_region[region][0] for region in regions_sorted),
    )


def shard_indices(total: int, num_shards: int, shard_index: int) -> range:
    """The global indices this shard owns, strided rather than blocked so every shard gets the same country mix.

    A record's content depends only on its global index and its position within its country, never on its shard.
    """
    if not 0 <= shard_index < num_shards:
        raise ValueError(f"shard {shard_index} outside 0..{num_shards - 1}")
    return range(shard_index, total, num_shards)


def _row_for(
    profile: Profile, seed: object, rendered: Mapping[str, object] | None = None
) -> dict[str, object]:
    """One output row: rendered values, canonical twins for the variant fields, and provenance.

    `rendered` is the spelling the gate graded; it is only recomputed on the ungated path.
    """
    if rendered is None:
        rendered = render_all(
            profile.values, profile_id=profile.profile_id, region=profile.region, seed=seed
        )
    row = profile.as_row()
    row.update({name: rendered.get(name) for name in PII_FIELDS})
    row.update({canonical_field(name): profile.values.get(name) for name in VARIANT_FIELDS})
    return row


def _checked_profile(
    index: int, allocation: Allocation, resources: Resources, config: BuildConfig, *, self_check: bool
) -> tuple[Profile, CheckOutcome | None]:
    """The record at a global index and, when gated, the gate's outcome, which holds the rendering it graded."""
    plan, position = allocation.locate(index)

    def factory(attempt: int) -> Profile:
        # Attempt 0 is the unretried record; later attempts draw fresh values, and the profile id never changes.
        return build_profile(index, position, plan, resources, config, attempt=attempt)

    if not self_check:
        return factory(0), None
    # Must match the seed `_row_for` renders with, or the gate grades a spelling the writer never emits.
    return enforce(factory, reference_date=config.reference_date, seed=config.seed)


def build_shard(
    out_dir: Path,
    shard_index: int,
    *,
    num_shards: int,
    allocation: Allocation,
    resources: Resources,
    config: BuildConfig,
    self_check: bool = True,
) -> ShardStats:
    """Generate, validate and write one shard."""
    writer = ShardWriter(out_dir, shard_index, num_shards=num_shards)
    stats = ShardStats(shard_index=shard_index)

    for index in shard_indices(allocation.total, num_shards, shard_index):
        profile, outcome = _checked_profile(index, allocation, resources, config, self_check=self_check)
        writer.add(_row_for(profile, config.seed, outcome.rendered if outcome is not None else None))
        stats.n_records += 1
        if outcome is None:
            continue
        if outcome.attempts > 1:
            stats.n_rebuilt += 1
        for name in outcome.nulled_fields:
            stats.n_nulled_fields[name] = stats.n_nulled_fields.get(name, 0) + 1
        for status, count in outcome.status_counts.items():
            stats.status_counts[status] = stats.status_counts.get(status, 0) + count

    writer.close()
    return stats


def defect_density(status_counts: dict[str, int]) -> float:
    """INVALID over all spans."""
    total = sum(status_counts.values())
    return status_counts.get("invalid", 0) / total if total else 0.0


def manifest_for(
    config: BuildConfig,
    allocation: Allocation,
    stats: ShardStats,
    *,
    num_shards: int,
    pack_dir: Path,
    self_check: bool,
    tier_shares: bool = True,
) -> dict[str, object]:
    """Everything needed to reproduce or re-grade the build.

    `reference_date` is recorded because card expiry and DOB/age agreement are judged against it.
    """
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


def _init_worker(
    pack_dir: Path, config: BuildConfig, regions: tuple[str, ...] | None, tier_shares: bool
) -> None:
    resources = Resources(pack_dir)
    _STATE["resources"] = resources
    _STATE["allocation"] = plan_allocation(resources, config.n_records, regions=regions, tier_shares=tier_shares)
    _STATE["config"] = config


def _build_one(args: tuple[Path, int, int, bool]) -> ShardStats:
    out_dir, shard_index, num_shards, self_check = args
    return build_shard(
        out_dir,
        shard_index,
        num_shards=num_shards,
        allocation=_STATE["allocation"],  # type: ignore[arg-type]
        resources=_STATE["resources"],  # type: ignore[arg-type]
        config=_STATE["config"],  # type: ignore[arg-type]
        self_check=self_check,
    )


def build_shards(
    out_dir: Path,
    shards: Sequence[int],
    *,
    num_shards: int,
    pack_dir: Path,
    config: BuildConfig,
    regions: tuple[str, ...] | None,
    tier_shares: bool,
    self_check: bool,
    workers: int,
) -> ShardStats:
    """Build `shards` of a `num_shards` build, in-process for one worker, and return their merged stats."""
    jobs = [(out_dir, index, num_shards, self_check) for index in shards]
    init_args = (pack_dir, config, regions, tier_shares)
    total = ShardStats(shard_index=-1)
    if workers <= 1:
        _init_worker(*init_args)
        for job in jobs:
            total.merge(_build_one(job))
    else:
        with mp.Pool(workers, initializer=_init_worker, initargs=init_args) as pool:
            for stats in pool.imap_unordered(_build_one, jobs):
                total.merge(stats)
    return total
