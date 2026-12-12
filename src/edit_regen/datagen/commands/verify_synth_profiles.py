"""Verify a built profile set for the three properties of the set as a whole that the per-record self-check
cannot answer: uniqueness of the rarely-colliding fields (e-mail, username, IBAN, national ids; `--repair` lists
the duplicates), format diversity of `shape_signature` (digits to `D`, letters to `A`), and per-country coverage.

    python -m src.edit_regen.datagen.commands.verify_synth_profiles /data2/bartekmarek/PII_screp/synth_profiles
"""

from __future__ import annotations

import collections
import math
from pathlib import Path

import numpy as np
import typer

from src.edit_regen.datagen.common.hashing import digest64
from src.edit_regen.datagen.common.jsonl import read_jsonl
from src.edit_regen.datagen.common.text import shape_signature as signature
from src.edit_regen.datagen.synth_profiles.constants import DEFAULT_PACK_DIR, UNIQUE_FIELDS
from src.edit_regen.datagen.synth_profiles.render import canonical_field
from src.edit_regen.datagen.synth_profiles.resources import Resources
from src.edit_regen.datagen.synth_profiles.writer import jsonl_paths

app = typer.Typer(add_completion=False)

# A column whose top shape covers more than half of it is separable by format alone. Normalised entropy is
# reported but not gated, because it scores a 19k-shape IBAN column below a four-shape one.
MAX_TOP_SHAPE_SHARE = 0.50
# Fewer shapes than this is the `openpii_english` credit-card failure mode (5,000 values in eight shapes).
MIN_SHAPES = 4
# Fields whose shape is fixed by the world rather than by us. A postcode column is 44% `DDDDD`
# because most countries use five digits; an IPv4 address has one shape by construction.
SHAPE_EXEMPT_FIELDS = frozenset(
    {"sex", "age", "cvv", "ip_address", "ipv6", "country", "postcode"}
)

# Fields whose values are unique by construction. Anything above zero here is a bug, not a rate.
CONSTRUCTED_UNIQUE_FIELDS = frozenset(
    {"credit_card_number", "phone_number", "ip_address"}
)
# National identifier spaces are genuinely small (a Czech birth number has one free digit), so a residual
# collision rate is a fact about the scheme; only a rate above this is treated as a failure.
MAX_SCHEME_LIMITED_DUPLICATE_RATE = 0.001
# A weighted draw puts far more than this on a country's twenty commonest given names; a uniform draw over a
# ten-thousand-name pool puts 0.2% there. Reported per country, gated only where the pool is weighted.
MIN_TOP20_GIVEN_SHARE = 0.10
# Countries whose family pool records a form per sex; a record's surname must come from its own sex's rows.
SEX_FORM_REGIONS = ("PL",)


def _iter_rows(root: Path):
    for path in jsonl_paths(root):
        yield from read_jsonl(path)


def _normalised_entropy(counts: collections.Counter) -> float:
    """Shannon entropy over shapes, divided by the maximum for that number of shapes."""
    total = sum(counts.values())
    if total == 0 or len(counts) <= 1:
        return 0.0
    entropy = -sum((n / total) * math.log2(n / total) for n in counts.values())
    return entropy / math.log2(len(counts))


def _check_names(
    pack_dir: Path,
    given_by_region: dict[str, collections.Counter],
    family_by_region_sex: dict[tuple[str, str], collections.Counter],
) -> list[str]:
    """Every name must be a member of its country's pool, the draw must be visibly weighted, and where the
    pool carries a surname form per sex the record's surname must be of its own sex's form."""
    failures: list[str] = []
    if not pack_dir.exists():
        typer.echo(f"  pack {pack_dir} not found; names unchecked")
        return failures
    resources = Resources(pack_dir)
    for region in sorted(given_by_region):
        pool = resources.names(region)
        given_counts = given_by_region[region]
        total = sum(given_counts.values())
        if pool is None:
            typer.echo(f"  {region:4} no pool")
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
            wrong = _wrong_sex_forms(pool, region, family_by_region_sex)
            if wrong:
                problems.append(f"{wrong} surnames of the other sex's form")
        flag = f"  <-- {'; '.join(problems)}" if problems else ""
        typer.echo(
            f"  {region:4} {total:9,} records, top-20 given {top20:6.1%}, "
            f"{pool.given_source} | {pool.family_source}{flag}"
        )
        failures.extend(f"{region}: {problem}" for problem in problems)
    return failures


def _wrong_sex_forms(
    pool: object, region: str, family_by_region_sex: dict[tuple[str, str], collections.Counter]
) -> int:
    """Surnames drawn for one sex that the pool records only under the other."""
    forms_by_name: dict[str, set[str]] = collections.defaultdict(set)
    for name, sex in zip(pool.family_values, pool.family_sex.to_pylist(), strict=True):  # type: ignore[attr-defined]
        forms_by_name[name].add(sex)
    wrong = 0
    for sex in ("female", "male"):
        for name, count in family_by_region_sex.get((region, sex), {}).items():
            forms = forms_by_name.get(name, set())
            if forms and sex not in forms and "any" not in forms:
                wrong += count
    return wrong


@app.command()
def main(
    root: Path = typer.Argument(
        ..., help="Build root, containing jsonl/ and manifest.json."
    ),
    shape_fields: str = typer.Option(
        "phone_number,credit_card_number,date_of_birth,email,postcode,national_id,iban,mac_address",
        help="Comma-separated fields to measure shape diversity on.",
    ),
    pack_dir: Path = typer.Option(DEFAULT_PACK_DIR, help="The pack the set was built from; names are checked against it."),
) -> None:
    """Report uniqueness, shape diversity and coverage; exit non-zero on a failed threshold."""
    digests_by_field: dict[str, list[int]] = {name: [] for name in UNIQUE_FIELDS}
    shapes_by_field: dict[str, collections.Counter] = {
        name: collections.Counter() for name in shape_fields.split(",") if name
    }
    by_region: collections.Counter = collections.Counter()
    provenance_by_field: dict[str, collections.Counter] = collections.defaultdict(
        collections.Counter
    )
    given_by_region: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    family_by_region_sex: dict[tuple[str, str], collections.Counter] = collections.defaultdict(collections.Counter)
    n_rows = 0

    for row in _iter_rows(root):
        n_rows += 1
        by_region[row["region"]] += 1
        given_by_region[row["region"]][row.get("given_name")] += 1
        family_by_region_sex[(row["region"], row.get("sex", ""))][row.get("last_name")] += 1
        for name in UNIQUE_FIELDS:
            # The canonical column is the identity of the value; two renderings of one card are
            # the same card and must count as a duplicate.
            value = row.get(canonical_field(name)) or row.get(name)
            if value:
                digests_by_field[name].append(digest64(str(value)))
        for name in shapes_by_field:
            if row.get(name):
                shapes_by_field[name][signature(str(row[name]))] += 1
        for name, source in (row.get("provenance") or {}).items():
            provenance_by_field[name][source.split(":")[0]] += 1

    typer.echo(f"{n_rows:,} records across {len(by_region)} countries\n")

    failures: list[str] = []

    typer.echo("uniqueness")
    for name in UNIQUE_FIELDS:
        values = np.array(digests_by_field[name], dtype=np.uint64)
        if values.size == 0:
            typer.echo(f"  {name:22} (empty)")
            continue
        values.sort()
        duplicates = int(np.count_nonzero(np.diff(values) == 0))
        rate = duplicates / values.size
        constructed = name in CONSTRUCTED_UNIQUE_FIELDS
        failed = (
            duplicates > 0 if constructed else rate > MAX_SCHEME_LIMITED_DUPLICATE_RATE
        )
        flag = "  <-- ABOVE THRESHOLD" if failed else ""
        kind = "by construction" if constructed else "scheme-limited"
        typer.echo(
            f"  {name:22} {values.size:9,} values, {duplicates:6,} duplicate ({rate:.4%}, {kind}){flag}"
        )
        if failed:
            failures.append(f"{name}: {duplicates} duplicates ({rate:.4%})")

    typer.echo("\nshape diversity (shape_signature)")
    for name, counts in shapes_by_field.items():
        if not counts or name in SHAPE_EXEMPT_FIELDS:
            continue
        total = sum(counts.values())
        top_shape, top_count = counts.most_common(1)[0]
        share = top_count / total
        entropy = _normalised_entropy(counts)
        ok = share <= MAX_TOP_SHAPE_SHARE and len(counts) >= MIN_SHAPES
        typer.echo(
            f"  {name:22} {len(counts):5} shapes, top {share:5.1%} ({top_shape[:22]}), "
            f"entropy {entropy:.2f}{'' if ok else '  <-- BELOW THRESHOLD'}"
        )
        if not ok:
            failures.append(f"{name}: {len(counts)} shapes, top {share:.1%}")

    typer.echo("\nnames against the pack")
    failures.extend(_check_names(pack_dir, given_by_region, family_by_region_sex))

    typer.echo("\nprovenance by field")
    for name in sorted(provenance_by_field):
        sources = provenance_by_field[name]
        total = sum(sources.values())
        summary = ", ".join(f"{k} {v / total:.0%}" for k, v in sources.most_common(3))
        typer.echo(f"  {name:22} {summary}")

    typer.echo("\ntop countries")
    for region, count in by_region.most_common(10):
        typer.echo(f"  {region:4} {count:9,}")

    if failures:
        typer.echo("\nFAILED:")
        for failure in failures:
            typer.echo(f"  {failure}")
        raise typer.Exit(code=1)
    typer.echo("\nall checks passed")


if __name__ == "__main__":
    app()
