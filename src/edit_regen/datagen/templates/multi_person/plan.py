"""Planning: the census rows that can be blocks, the documents per K and composition, and which blocks each
document is made of."""

from __future__ import annotations

import itertools
import math
import random
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from ...synth_profiles.writer import write_manifest
from .common import (
    HYBRID,
    K_VALUES,
    MAX_K,
    MERGED,
    NATURAL,
    NATURAL_MIN_GROUPS,
    QUOTAS_NAME,
    SINGLE,
    TRAIN,
    VALIDATION,
    Ref,
    Settings,
    refs_of,
    rng_for,
)

# Replacement blocks kept per (language, split), as a share of the blocks it needs plus a floor.
RESERVE_SHARE: Final = 0.05
RESERVE_FLOOR: Final = 50


def candidates(frame: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """The census rows that can be blocks: clean single-person templates with `fallback_groups`+ core groups, and
    natural records of 2..`MAX_K` persons each with `NATURAL_MIN_GROUPS`+; one value per field, within the token
    cap. `rich` marks the first-choice singles (`min_groups`+)."""
    single = (frame["kind"] == SINGLE) & (frame["min_groups"] >= settings.fallback_groups)
    natural = (
        (frame["kind"] == NATURAL)
        & frame["persons"].between(2, MAX_K)
        & (frame["min_groups"] >= NATURAL_MIN_GROUPS)
    )
    keep = (single | natural) & (frame["max_values"] <= 1) & frame["tokens"].between(0, settings.max_tokens)
    out = frame[keep].copy()
    out["split"] = np.where(out["bucket"] < settings.validation_percent, VALIDATION, TRAIN)
    out["rich"] = out["min_groups"] >= settings.min_groups
    return out.reset_index(drop=True)


def single_pools(blocks: pd.DataFrame) -> pd.DataFrame:
    """Single blocks per language, rich and fallback, the largest rich pool first."""
    single = blocks[blocks["kind"] == SINGLE]
    pools = (
        single.groupby(["language", "rich"]).size().unstack(fill_value=0).rename(columns={True: "rich", False: "fallback"})
    )
    return pools.sort_values("rich", ascending=False)


def natural_counts(blocks: pd.DataFrame) -> dict[int, int]:
    """Natural records per K."""
    return blocks[blocks["kind"] == NATURAL].groupby("persons").size().to_dict()


def write_quotas(work_dir: Path, settings: Settings, quotas: Quotas) -> dict[str, Any]:
    """The settings and quotas, written to `work_dir/quotas.json`."""
    payload = {"settings": settings.as_dict(), "quotas": quotas.as_dict()}
    write_manifest(work_dir / QUOTAS_NAME, payload)
    return payload


# --- Quotas --------------------------------------------------------------------------------------------------------


def water_fill(weights: Mapping[str, float], capacity: Mapping[str, float], total: float) -> dict[str, float]:
    """Shares of `total` in proportion to `weights` with no key above its `capacity`; what a capped key cannot take
    goes to the others in the same proportion. The shares sum to less than 1 when the capacities cannot hold
    `total`."""
    shares: dict[str, float] = {}
    active = sorted(key for key in weights if weights[key] > 0)
    remaining = 1.0
    while active and remaining > 0 and total > 0:
        weight_sum = sum(weights[key] for key in active)
        capped = [key for key in active if remaining * weights[key] / weight_sum * total > capacity[key]]
        if not capped:
            shares.update({key: remaining * weights[key] / weight_sum for key in active})
            break
        for key in capped:
            shares[key] = capacity[key] / total
            remaining -= shares[key]
        active = [key for key in active if key not in capped]
    return {key: shares.get(key, 0.0) for key in sorted(weights)}


def apportion(total: int, shares: Mapping[str, float]) -> dict[str, int]:
    """Whole numbers in proportion to `shares` (largest remainder) summing to `total` times the shares' sum."""
    raw = {key: total * share for key, share in shares.items()}
    counts = {key: math.floor(value) for key, value in raw.items()}
    left = round(sum(raw.values())) - sum(counts.values())
    for key in sorted(raw, key=lambda key: (counts[key] - raw[key], key))[: max(left, 0)]:
        counts[key] += 1
    return counts


@dataclass(frozen=True)
class Quotas:
    """Documents per K and composition (merged ones per language), the language shares and capacities behind them,
    and what the targets lack."""

    natural: Mapping[int, int]
    hybrid: Mapping[int, int]
    merged: Mapping[int, Mapping[str, int]]
    shares: Mapping[str, float]
    capacity: Mapping[str, int]
    shortfall: Mapping[int, int]

    def as_dict(self) -> dict[str, Any]:
        """JSON-ready form."""
        return {
            "natural": {str(k): n for k, n in sorted(self.natural.items())},
            "hybrid": {str(k): n for k, n in sorted(self.hybrid.items())},
            "merged": {str(k): dict(sorted(by_language.items())) for k, by_language in sorted(self.merged.items())},
            "shares": {language: round(share, 5) for language, share in sorted(self.shares.items())},
            "capacity": dict(sorted(self.capacity.items())),
            "shortfall": {str(k): n for k, n in sorted(self.shortfall.items())},
        }


def hybrid_mix(k: int, count: int) -> dict[str, int]:
    """How `count` hybrid documents of K persons are made: K=3 is a natural pair plus a single block; K=4 is half two
    natural pairs, half a natural pair plus two singles."""
    if k == 3:
        return {"2+1": count}
    if k == 4:
        return {"2+2": count // 2, "2+1+1": count - count // 2}
    return {}


def natural_uses(mix: Mapping[str, int]) -> int:
    """Natural pairs a hybrid mix consumes."""
    return sum(count * recipe.split("+").count("2") for recipe, count in mix.items())


def single_uses(mix: Mapping[str, int]) -> int:
    """Single blocks a hybrid mix consumes."""
    return sum(count * recipe.split("+").count("1") for recipe, count in mix.items())


def plan_quotas(blocks: pd.DataFrame, settings: Settings) -> Quotas:
    """Documents per K: every natural record up to the target, `hybrid_share` of K=3 and K=4 as hybrids (each
    natural pair in at most `max_uses` of them), the rest merged. Merged documents spread over languages with weights
    `rich pool ** temper`, water-filled so no language needs more single blocks than `max_uses` times its pool."""
    targets = settings.targets
    single = blocks[blocks["kind"] == SINGLE]
    natural = blocks[blocks["kind"] == NATURAL]
    natural_by_k = natural.groupby("persons").size()
    natural_quota = {k: min(int(natural_by_k.get(k, 0)), targets.get(k, 0)) if k > 1 else 0 for k in K_VALUES}
    hybrid_quota = {k: round(settings.hybrid_share * targets.get(k, 0)) if k >= 3 else 0 for k in K_VALUES}
    pairs = int(natural_by_k.get(2, 0))
    wanted = sum(natural_uses(hybrid_mix(k, n)) for k, n in hybrid_quota.items())
    if wanted > settings.max_uses * pairs:
        scale = settings.max_uses * pairs / wanted
        hybrid_quota = {k: math.floor(n * scale) for k, n in hybrid_quota.items()}
    merged_total = {k: max(targets.get(k, 0) - natural_quota[k] - hybrid_quota[k], 0) for k in K_VALUES}
    rich_pool = single[single["rich"]].groupby("language").size()
    pool = single.groupby("language").size()
    languages = sorted(pool.index)
    hybrid_singles = sum(single_uses(hybrid_mix(k, n)) for k, n in hybrid_quota.items())
    capacity = {
        language: max(settings.max_uses * int(pool[language]) - (hybrid_singles if language == "en" else 0), 0)
        for language in languages
    }
    weights = {language: float(rich_pool.get(language, 0)) ** settings.temper for language in languages}
    needed = sum(k * n for k, n in merged_total.items())
    shares = water_fill(weights, capacity, needed)
    merged = {k: apportion(n, shares) for k, n in merged_total.items()}
    shortfall = {
        k: targets.get(k, 0) - natural_quota[k] - hybrid_quota[k] - sum(merged[k].values()) for k in K_VALUES
    }
    return Quotas(
        natural=natural_quota,
        hybrid=hybrid_quota,
        merged=merged,
        shares=shares,
        capacity=capacity,
        shortfall={k: n for k, n in shortfall.items() if n > 0},
    )


# --- Selection -----------------------------------------------------------------------------------------------------


@dataclass
class DocPlan:
    """One document to assemble: its persons, composition, language, split and blocks (natural records first)."""

    k: int
    composition: str
    language: str
    split: str
    # None marks a slot a single block is still to be dealt to.
    refs: list[Ref | None]


def _sorted_refs(frame: pd.DataFrame) -> list[Ref]:
    return sorted(refs_of(frame))


def block_sequence(pool: pd.DataFrame, settings: Settings, rng: random.Random) -> list[Ref]:
    """The order single blocks of one language and split are dealt in: first uses of rich blocks (all five groups,
    then fewer), then their second uses, then the fallback blocks the same way; each block at most `max_uses` times."""
    rich = pool[pool["rich"]]
    fallback = pool[~pool["rich"]]
    sequence: list[Ref] = []
    for part in (rich, fallback):
        ranked: list[Ref] = []
        for groups in sorted(part["min_groups"].unique(), reverse=True):
            refs = _sorted_refs(part[part["min_groups"] == groups])
            rng.shuffle(refs)
            ranked.extend(refs)
        sequence.extend(ranked * settings.max_uses)
    return sequence


def _natural_plans(natural: pd.DataFrame, quotas: Quotas, settings: Settings) -> list[DocPlan]:
    """The natural records of each K > 1 the quota takes, in a random order."""
    plans: list[DocPlan] = []
    split_by_ref = dict(zip(refs_of(natural), natural["split"]))
    for k in K_VALUES[1:]:
        refs = _sorted_refs(natural[natural["persons"] == k])
        rng_for(settings, NATURAL, k).shuffle(refs)
        plans.extend(DocPlan(k, NATURAL, "en", split_by_ref[ref], [ref]) for ref in refs[: quotas.natural[k]])
    return plans


def _hybrid_plans(natural: pd.DataFrame, quotas: Quotas, settings: Settings, shortfall: Counter[str]) -> list[DocPlan]:
    """Hybrids: natural pairs, each in at most `max_uses` hybrids, joined within their split; their single slots
    stay open. A hybrid no pair is left for counts in `shortfall`."""
    plans: list[DocPlan] = []
    pairs = natural[natural["persons"] == 2]
    for split in (TRAIN, VALIDATION):
        split_pairs = _sorted_refs(pairs[pairs["split"] == split])
        rng_for(settings, HYBRID, split).shuffle(split_pairs)
        cycle = iter(split_pairs * settings.max_uses)
        share = len(split_pairs) / max(len(pairs), 1)
        for k in (3, 4):
            for recipe, count in hybrid_mix(k, round(quotas.hybrid[k] * share)).items():
                for _ in range(count):
                    natural_refs = list(itertools.islice(cycle, recipe.count("2")))
                    if len(natural_refs) < recipe.count("2"):
                        shortfall[f"hybrid_k{k}"] += 1
                        continue
                    plans.append(DocPlan(k, HYBRID, "en", split, [*natural_refs, *[None] * recipe.count("1")]))
    return plans


def _merged_plans(single: pd.DataFrame, quotas: Quotas) -> list[DocPlan]:
    """Merged documents of each language, spread over the splits like its single blocks; every slot open."""
    plans: list[DocPlan] = []
    for k, by_language in quotas.merged.items():
        for language, count in by_language.items():
            pool = single[single["language"] == language]
            validation = round(count * (pool["split"] == VALIDATION).sum() / max(len(pool), 1))
            for split, n in ((VALIDATION, validation), (TRAIN, count - validation)):
                plans.extend(DocPlan(k, MERGED, language, split, [None] * k) for _ in range(n))
    return plans


def _deal_singles(
    plans: list[DocPlan], single: pd.DataFrame, settings: Settings
) -> tuple[dict[tuple[str, str], list[Ref]], set[int]]:
    """Deal single blocks to the open slots of each (language, split), in a random slot order. Returns the
    replacement blocks of each (language, split) and the plans some slot of which no block was left for."""
    reserves: dict[tuple[str, str], list[Ref]] = {}
    slots_by_pool: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    for plan_index, plan in enumerate(plans):
        for slot, ref in enumerate(plan.refs):
            if ref is None:
                slots_by_pool[(plan.language, plan.split)].append((plan_index, slot))
    dropped: set[int] = set()
    for key in sorted(slots_by_pool):
        language, split = key
        pool = single[(single["language"] == language) & (single["split"] == split)]
        rng = rng_for(settings, MERGED, language, split)
        sequence = block_sequence(pool, settings, rng)
        slots = slots_by_pool[key]
        rng.shuffle(slots)
        for (plan_index, slot), ref in zip(slots, sequence):
            plans[plan_index].refs[slot] = ref
        for plan_index, _ in slots[len(sequence) :]:
            dropped.add(plan_index)
        reserve_size = math.ceil(RESERVE_SHARE * len(slots)) + RESERVE_FLOOR
        reserves[key] = sequence[len(slots) : len(slots) + reserve_size]
    return reserves, dropped


def plan_documents(
    blocks: pd.DataFrame, quotas: Quotas, settings: Settings
) -> tuple[list[DocPlan], dict[tuple[str, str], list[Ref]], Counter[str]]:
    """Every document's blocks, the replacement blocks of each (language, split), and the documents no block was
    left for."""
    shortfall: Counter[str] = Counter()
    natural = blocks[blocks["kind"] == NATURAL]
    single = blocks[blocks["kind"] == SINGLE]
    plans = [
        *_natural_plans(natural, quotas, settings),
        *_hybrid_plans(natural, quotas, settings, shortfall),
        *_merged_plans(single, quotas),
    ]
    reserves, dropped = _deal_singles(plans, single, settings)
    for plan_index in sorted(dropped):
        shortfall[f"no_block_k{plans[plan_index].k}"] += 1
    kept = [plan for index, plan in enumerate(plans) if index not in dropped]
    return kept, reserves, shortfall
