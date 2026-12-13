"""Checks of a built profile set as a whole, which the per-record self-check cannot answer.

Uniqueness of the fields that must not repeat, format diversity of `shape_signature` (digits to `D`,
letters to `A`), names against the pack's pools, and the provenance and country mix. Every check
prints its table and returns the failures, so the caller decides how to exit.
"""

from __future__ import annotations

import collections
import math
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from ..common.hashing import digest64
from ..common.jsonl import read_jsonl
from ..common.text import shape_signature as signature
from .constants import UNIQUE_FIELDS
from .render import canonical_field
from .resources import Resources
from .writer import JSONL_DIR

Echo = Callable[[str], None]

# A column whose top shape covers more than half of it is separable by format alone. Normalized entropy is
# reported but not gated, because it scores a 19k-shape IBAN column below a four-shape one.
MAX_TOP_SHAPE_SHARE = 0.50
# Fewer shapes than this is the `openpii_english` credit-card failure mode (5,000 values in eight shapes).
MIN_SHAPES = 4
# Fields whose shape is fixed by the world rather than by us. A postcode column is 44% `DDDDD`
# because most countries use five digits; an IPv4 address has one shape by construction.
SHAPE_EXEMPT_FIELDS = frozenset({"sex", "age", "cvv", "ip_address", "ipv6", "country", "postcode"})
# Fields whose values are unique by construction. Anything above zero here is a bug, not a rate.
CONSTRUCTED_UNIQUE_FIELDS = frozenset({"credit_card_number", "phone_number", "ip_address"})
# National identifier spaces are genuinely small (a Czech birth number has one free digit), so a residual
# collision rate is a fact about the scheme; only a rate above this is treated as a failure.
MAX_SCHEME_LIMITED_DUPLICATE_RATE = 0.001
# A weighted draw puts far more than this on a country's twenty commonest given names; a uniform draw over a
# ten-thousand-name pool puts 0.2% there. Reported per country, gated only where the pool is weighted.
MIN_TOP20_GIVEN_SHARE = 0.10
# Countries whose family pool records a form per sex; a record's surname must come from its own sex's rows.
SEX_FORM_REGIONS = ("PL",)


def verify_set(root: Path, *, shape_fields: Sequence[str], pack_dir: Path, echo: Echo) -> list[str]:
    """Run every check over the set under `root`, printing each table; returns the failed thresholds."""
    digests_by_field: dict[str, list[int]] = {name: [] for name in UNIQUE_FIELDS}
    shapes_by_field = {name: collections.Counter() for name in shape_fields}
    by_region: collections.Counter = collections.Counter()
    provenance_by_field: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    given_by_region: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    family_by_region_sex: dict[tuple[str, str], collections.Counter] = collections.defaultdict(collections.Counter)
    n_rows = 0
    for path in sorted((Path(root) / JSONL_DIR).glob("*.jsonl.gz")):
        for row in read_jsonl(path):
            n_rows += 1
            by_region[row["region"]] += 1
            given_by_region[row["region"]][row.get("given_name")] += 1
            family_by_region_sex[(row["region"], row.get("sex", ""))][row.get("last_name")] += 1
            for name in UNIQUE_FIELDS:
                # The canonical column is the identity of the value; two renderings of one card are the same card.
                value = row.get(canonical_field(name)) or row.get(name)
                if value:
                    digests_by_field[name].append(digest64(str(value)))
            for name in shapes_by_field:
                if row.get(name):
                    shapes_by_field[name][signature(str(row[name]))] += 1
            for name, source in (row.get("provenance") or {}).items():
                provenance_by_field[name][source.split(":")[0]] += 1
    echo(f"{n_rows:,} records across {len(by_region)} countries\n")

    failures: list[str] = []
    echo("uniqueness")
    failures.extend(check_uniqueness(digests_by_field, echo))
    echo("\nshape diversity (shape_signature)")
    failures.extend(check_shapes(shapes_by_field, echo))
    echo("\nnames against the pack")
    failures.extend(check_names(pack_dir, given_by_region, family_by_region_sex, echo))
    echo("\nprovenance by field")
    for name in sorted(provenance_by_field):
        sources = provenance_by_field[name]
        total = sum(sources.values())
        echo(f"  {name:22} {', '.join(f'{k} {v / total:.0%}' for k, v in sources.most_common(3))}")
    echo("\ntop countries")
    for region, count in by_region.most_common(10):
        echo(f"  {region:4} {count:9,}")
    return failures


def check_uniqueness(digests_by_field: dict[str, list[int]], echo: Echo) -> list[str]:
    """Duplicates per unique field: none allowed where the field is unique by construction, a small rate elsewhere."""
    failures: list[str] = []
    for name in UNIQUE_FIELDS:
        values = np.array(digests_by_field[name], dtype=np.uint64)
        if values.size == 0:
            echo(f"  {name:22} (empty)")
            continue
        values.sort()
        duplicates = int(np.count_nonzero(np.diff(values) == 0))
        rate = duplicates / values.size
        constructed = name in CONSTRUCTED_UNIQUE_FIELDS
        failed = duplicates > 0 if constructed else rate > MAX_SCHEME_LIMITED_DUPLICATE_RATE
        flag = "  <-- ABOVE THRESHOLD" if failed else ""
        kind = "by construction" if constructed else "scheme-limited"
        echo(f"  {name:22} {values.size:9,} values, {duplicates:6,} duplicate ({rate:.4%}, {kind}){flag}")
        if failed:
            failures.append(f"{name}: {duplicates} duplicates ({rate:.4%})")
    return failures


def check_shapes(shapes_by_field: dict[str, collections.Counter], echo: Echo) -> list[str]:
    """Per measured field, whether its format alone would give it away."""
    failures: list[str] = []
    for name, counts in shapes_by_field.items():
        if not counts or name in SHAPE_EXEMPT_FIELDS:
            continue
        total = sum(counts.values())
        top_shape, top_count = counts.most_common(1)[0]
        share = top_count / total
        # Shannon entropy over shapes, divided by the maximum for that number of shapes.
        entropy = 0.0
        if len(counts) > 1:
            entropy = -sum((n / total) * math.log2(n / total) for n in counts.values()) / math.log2(len(counts))
        ok = share <= MAX_TOP_SHAPE_SHARE and len(counts) >= MIN_SHAPES
        echo(
            f"  {name:22} {len(counts):5} shapes, top {share:5.1%} ({top_shape[:22]}), "
            f"entropy {entropy:.2f}{'' if ok else '  <-- BELOW THRESHOLD'}"
        )
        if not ok:
            failures.append(f"{name}: {len(counts)} shapes, top {share:.1%}")
    return failures


def check_names(
    pack_dir: Path,
    given_by_region: dict[str, collections.Counter],
    family_by_region_sex: dict[tuple[str, str], collections.Counter],
    echo: Echo,
) -> list[str]:
    """Every name must be a member of its country's pool, the draw must be visibly weighted, and where the
    pool carries a surname form per sex the record's surname must be of its own sex's form."""
    failures: list[str] = []
    if not pack_dir.exists():
        echo(f"  pack {pack_dir} not found; names unchecked")
        return failures
    resources = Resources(pack_dir)
    for region in sorted(given_by_region):
        pool = resources.names(region)
        given_counts = given_by_region[region]
        total = sum(given_counts.values())
        if pool is None:
            echo(f"  {region:4} no pool")
            failures.append(f"{region}: names drawn without a pool")
            continue
        given_pool, family_pool = set(pool.given_values), set(pool.family_values)
        family_counts: collections.Counter = collections.Counter()
        for (family_region, _sex), counts in family_by_region_sex.items():
            if family_region == region:
                family_counts.update(counts)
        foreign_given = sum(count for name, count in given_counts.items() if name not in given_pool)
        foreign_family = sum(count for name, count in family_counts.items() if name not in family_pool)
        top20 = sum(count for _, count in given_counts.most_common(20)) / total
        weighted = len({round(w, 9) for w in pool.given_weight.to_pylist()}) > 1
        problems = []
        if foreign_given or foreign_family:
            problems.append(f"{foreign_given + foreign_family} names outside the pool")
        if weighted and top20 < MIN_TOP20_GIVEN_SHARE:
            problems.append(f"top-20 given share {top20:.1%} on a weighted pool")
        if region in SEX_FORM_REGIONS:
            # Surnames drawn for one sex that the pool records only under the other.
            forms_by_name: dict[str, set[str]] = collections.defaultdict(set)
            for name, sex in zip(pool.family_values, pool.family_sex.to_pylist(), strict=True):
                forms_by_name[name].add(sex)
            wrong = 0
            for sex in ("female", "male"):
                for name, count in family_by_region_sex.get((region, sex), {}).items():
                    forms = forms_by_name.get(name, set())
                    if forms and sex not in forms and "any" not in forms:
                        wrong += count
            if wrong:
                problems.append(f"{wrong} surnames of the other sex's form")
        flag = f"  <-- {'; '.join(problems)}" if problems else ""
        sources = f"{pool.given_source} | {pool.family_source}"
        echo(f"  {region:4} {total:9,} records, top-20 given {top20:6.1%}, {sources}{flag}")
        failures.extend(f"{region}: {problem}" for problem in problems)
    return failures
