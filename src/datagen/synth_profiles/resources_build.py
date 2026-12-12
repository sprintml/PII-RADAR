"""Offline construction of the resource pack the generator reads.

Everything expensive happens here once. The pack is Arrow IPC rather than Python containers so
forked workers share it through the page cache instead of copying on refcount writes.
"""

from __future__ import annotations

import json
import multiprocessing as mp
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.feather as feather

from ..common.value_patterns import ZIPCODE_RE
from ..pii_quality import gazetteers
from ..pii_quality.checks.geo import ZIP_PATTERN_BY_REGION
from ..pii_quality.checks.identifiers import STDNUM_MODULES_BY_KIND_REGION
from . import emails, identifiers, name_pools, tables
from .constants import MIN_NAME_POOL
from .name_registries import zip_member_lines
from .phones import build_prefix_tables, capacity

# GeoNames postal dump columns.
POSTAL_COUNTRY = 0
POSTAL_CODE = 1
POSTAL_PLACE = 2
POSTAL_ADMIN1 = 3
POSTAL_MIN_COLUMNS = 4

# GeoNames writes some countries dual-script in one field (`Айтос / Ajtos`).
PLACE_SEPARATOR = "/"

# O*NET text dump members.
ONET_OCCUPATION_MEMBER = "Occupation Data.txt"
ONET_ALTERNATE_MEMBER = "Alternate Titles.txt"

GEO_DIR = "geo"
NAMES_DIR = "names"
PHONES_FILE = "phones.json"
OCCUPATIONS_FILE = "occupations.feather"
CAPABILITIES_FILE = "capabilities.json"
SHAPES_FILE = "identifier_shapes.json"
MANIFEST_FILE = "manifest.json"

NAME_SEX_COLUMN = "sex"
NAME_WEIGHT_COLUMN = "weight"
NAME_SOURCE_COLUMN = "source"


def _downloads_dir() -> Path:
    return gazetteers.REFERENCE_DIR / "_downloads"


def usable_place(place: str) -> str | None:
    """The spelling of a postal place name the cities gazetteer knows, or None; unknown cities score SUSPECT."""
    for candidate in (part.strip() for part in place.split(PLACE_SEPARATOR)):
        if candidate and gazetteers.contains(gazetteers.CITIES, candidate):
            return candidate
    return None


def postcode_is_usable(region: str, postcode: str) -> bool:
    """Whether this code can be emitted, verbatim or completed, without failing its own country's pattern."""
    # `zip_charset` is region-independent and INVALID on a miss, so it gates everything.
    if not ZIPCODE_RE.fullmatch(postcode):
        return False
    if region in tables.POSTCODE_COMPLETION_BY_REGION:
        return True
    pattern = ZIP_PATTERN_BY_REGION.get(region)
    return pattern is None or bool(pattern.fullmatch(postcode))


def iter_postal_rows(archive: Path) -> Iterator[tuple[str, str, str, str]]:
    """`(region, postcode, city, state)` for every usable postal row whose place is in the gazetteer."""
    for line in zip_member_lines(archive, "allCountries.txt"):
        columns = line.rstrip("\n").split("\t")
        if len(columns) <= POSTAL_MIN_COLUMNS:
            continue
        region, postcode, place = columns[POSTAL_COUNTRY], columns[POSTAL_CODE], columns[POSTAL_PLACE]
        if not region or not postcode or not place:
            continue
        region, postcode = region.upper(), postcode.strip()
        if not postcode_is_usable(region, postcode):
            continue
        city = usable_place(place)
        if city is None:
            continue
        yield region, postcode, city, columns[POSTAL_ADMIN1].strip()


def build_geo_tables(pack_dir: Path, *, archive: Path | None = None) -> dict[str, int]:
    """Write one Arrow table of `(postcode, city, state)` per country and return the row counts.

    Rows are deduplicated on `(postcode, city)` so the city draw is not biased toward multi-entry places.
    """
    source = archive or (_downloads_dir() / "zip_allCountries.zip")
    out_dir = pack_dir / GEO_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    # A stale file from an earlier build would keep feeding values the current filters reject.
    for stale in out_dir.glob("*.feather"):
        stale.unlink()

    seen_by_region: dict[str, set[tuple[str, str]]] = {}
    rows_by_region: dict[str, list[tuple[str, str, str]]] = {}
    for region, postcode, city, state in iter_postal_rows(source):
        key = (postcode, city)
        seen = seen_by_region.setdefault(region, set())
        if key in seen:
            continue
        seen.add(key)
        rows_by_region.setdefault(region, []).append((postcode, city, state))

    counts = {}
    for region in sorted(rows_by_region):
        rows = rows_by_region[region]
        table = pa.table(
            {
                "postcode": pa.array([r[0] for r in rows], pa.string()),
                "city": pa.array([r[1] for r in rows], pa.string()),
                "state": pa.array([r[2] for r in rows], pa.string()),
            }
        )
        feather.write_feather(table, out_dir / f"{region}.feather", compression="uncompressed")
        counts[region] = len(rows)
    return counts


def build_name_pools(pack_dir: Path, *, regions: Sequence[str]) -> dict[str, dict[str, object]]:
    """Write weighted `given` and `family` pools per country and return, per region, the sizes and source labels.

    The source policy is `name_pools.source_spec_for`; every pool is cleaned the same way regardless of source.
    """
    from names_dataset import NameDataset

    dataset = NameDataset()
    covered = frozenset(dataset.get_country_codes(alpha_2=True))
    out_dir = pack_dir / NAMES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("*.feather"):
        stale.unlink()

    summary: dict[str, dict[str, object]] = {}
    cache: dict[str, name_pools.NamePoolRows] = {}
    for region in sorted(regions):
        spec = name_pools.source_spec_for(region, covered_by_names_dataset=covered)
        # Every fallback region sharing a names-dataset pool (donors included) shares one cleaned copy.
        key = spec if spec.startswith(name_pools.SOURCE_NAMES_DATASET) else f"{region}:{spec}"
        if key not in cache:
            cache[key] = name_pools.build_pool(region, spec, dataset=dataset)
        pool = cache[key]
        if len(pool.given) < MIN_NAME_POOL or len(pool.family) < MIN_NAME_POOL:
            continue
        feather.write_feather(
            _name_table("given", pool.given, pool.given_source),
            out_dir / f"{region}.given.feather",
            compression="uncompressed",
        )
        feather.write_feather(
            _name_table("family", pool.family, pool.family_source),
            out_dir / f"{region}.family.feather",
            compression="uncompressed",
        )
        summary[region] = {
            "given": len(pool.given),
            "family": len(pool.family),
            "given_source": pool.given_source,
            "family_source": pool.family_source,
            "script_relaxed": pool.script_relaxed,
        }
    return summary


def _name_table(column: str, rows: Sequence[name_pools.NameRow], source: str) -> pa.Table:
    return pa.table(
        {
            column: pa.array([row.name for row in rows], pa.string()),
            NAME_SEX_COLUMN: pa.array([row.sex for row in rows], pa.string()),
            NAME_WEIGHT_COLUMN: pa.array([row.weight for row in rows], pa.float64()),
            NAME_SOURCE_COLUMN: pa.array([source] * len(rows), pa.string()),
        }
    )


def build_occupations(pack_dir: Path, *, archive: Path | None = None) -> int:
    """O*NET titles, which `textlike` checks English records against."""
    source = archive or (_downloads_dir() / "database_db_29_0_text.zip")
    titles: set[str] = set()
    for member, column in ((ONET_OCCUPATION_MEMBER, 1), (ONET_ALTERNATE_MEMBER, 1)):
        # `zip_member_lines` is a generator, so its `FileNotFoundError` surfaces inside the loop, not at the call.
        try:
            for index, line in enumerate(zip_member_lines(source, member)):
                if index == 0:
                    continue
                columns = line.rstrip("\n").split("\t")
                if len(columns) > column and columns[column].strip():
                    titles.add(columns[column].strip())
        except FileNotFoundError:
            continue
    ordered = sorted(titles)
    feather.write_feather(
        pa.table({"title": pa.array(ordered, pa.string())}),
        pack_dir / OCCUPATIONS_FILE,
        compression="uncompressed",
    )
    return len(ordered)


def write_phones(path: Path, prefixes_by_region: Mapping[str, Sequence[str]]) -> int:
    """Write a `phones.json` prefix table, regions sorted; returns how many regions it holds."""
    payload = {region: list(prefixes) for region, prefixes in sorted(prefixes_by_region.items())}
    path.write_text(json.dumps(payload, indent=0, sort_keys=True), encoding="utf-8")
    return len(payload)


def postal_regions_on_disk() -> tuple[str, ...]:
    """Countries the validator has a postal registry for -- the outer bound on geographic coverage."""
    if not gazetteers.POSTAL_DIR.exists():
        return ()
    return tuple(sorted(path.name.split(".")[0].upper() for path in gazetteers.POSTAL_DIR.glob("*.tsv.gz")))



# --- the whole pack -------------------------------------------------------------------------


def build_pack(
    out: Path,
    *,
    seed: int,
    workers: int,
    prefix_limit: int,
    skip_geo: bool,
    skip_phones: bool,
    skip_shapes: bool,
    echo: Callable[[str], None] = print,
) -> None:
    """Build every table the generator needs, then print the per-country capability report.

    Each `skip_*` reuses that table when the pack already has it; the rest is always rebuilt.
    """
    counts_by_region = _geo_counts(out, skip=skip_geo, echo=echo)
    regions = sorted(set(postal_regions_on_disk()) | set(counts_by_region))
    echo(f"regions: {len(regions)} with a postal registry on disk")

    echo("names: building per-country pools (registers, curated lists, names-dataset fallback)")
    name_summary = build_name_pools(out, regions=regions)
    echo(f"names: {len(name_summary)} countries covered")

    prefixes_by_region = _phone_tables(out, regions, seed=seed, workers=workers, limit=prefix_limit, skip=skip_phones, echo=echo)
    _identifier_shapes(out, seed=seed, workers=workers, skip=skip_shapes, echo=echo)

    echo("occupations: reading the O*NET dump")
    n_occupations = build_occupations(out)
    echo(f"occupations: {n_occupations:,} titles")

    _email_mix(out, echo=echo)

    capability_by_region = {
        region: {
            "postcodes": counts_by_region.get(region, 0),
            "names": min(
                int(name_summary.get(region, {}).get("given", 0)),
                int(name_summary.get(region, {}).get("family", 0)),
            ),
            "name_source": _name_source_label(name_summary.get(region)),
            "phone_capacity": capacity(prefixes_by_region.get(region, [])),
            "language": tables.LANGUAGE_BY_REGION.get(region, "en"),
        }
        for region in regions
    }
    (out / CAPABILITIES_FILE).write_text(json.dumps(capability_by_region, indent=2, sort_keys=True), encoding="utf-8")
    (out / MANIFEST_FILE).write_text(
        json.dumps({"seed": seed, "prefix_limit": prefix_limit, "n_regions": len(regions)}, indent=2),
        encoding="utf-8",
    )

    echo("\ncc   postcodes    names  phone-capacity  name-source")
    for region in sorted(capability_by_region, key=lambda r: -capability_by_region[r]["postcodes"]):
        row = capability_by_region[region]
        echo(f"{region:4} {row['postcodes']:9,} {row['names']:8,} {row['phone_capacity']:15,}  {row['name_source']}")


def _geo_counts(out: Path, *, skip: bool, echo: Callable[[str], None]) -> dict[str, int]:
    """Rows per country of the geo tables; a reused table reports 0 rows, the count is not stored."""
    if skip and (out / GEO_DIR).exists():
        counts_by_region = {path.stem: 0 for path in (out / GEO_DIR).glob("*.feather")}
        echo(f"geo: reusing {len(counts_by_region)} country tables")
        return counts_by_region
    echo("geo: streaming the GeoNames postal dump (a few minutes)")
    counts_by_region = build_geo_tables(out)
    echo(f"geo: {len(counts_by_region)} countries, {sum(counts_by_region.values()):,} usable rows")
    return counts_by_region


def _phone_tables(
    out: Path, regions: Sequence[str], *, seed: int, workers: int, limit: int, skip: bool, echo: Callable[[str], None]
) -> dict[str, list[str]]:
    if skip and (out / PHONES_FILE).exists():
        prefixes_by_region = json.loads((out / PHONES_FILE).read_text(encoding="utf-8"))
        echo(f"phones: reusing {len(prefixes_by_region)} region tables")
        return prefixes_by_region
    echo(f"phones: verifying prefixes exhaustively on {workers} processes")
    results = build_prefix_tables(regions, seed=seed, limit=limit, processes=workers)
    prefixes_by_region = {region: prefixes for region, prefixes in results if prefixes}
    write_phones(out / PHONES_FILE, prefixes_by_region)
    echo(f"phones: {len(prefixes_by_region)} regions verified")
    return prefixes_by_region


def _shape_job(args: tuple[str, int]) -> tuple[str, dict | None]:
    module_name, seed = args
    shape = identifiers.probe_module_shape(module_name, seed=seed)
    if shape is None:
        return module_name, None
    return module_name, identifiers.shapes_as_dict({module_name: shape})[module_name]


def _identifier_shapes(out: Path, *, seed: int, workers: int, skip: bool, echo: Callable[[str], None]) -> None:
    """Probe every `stdnum` module the validator applies for the shape it can be generated in."""
    if skip and (out / SHAPES_FILE).exists():
        shape_payload = json.loads((out / SHAPES_FILE).read_text(encoding="utf-8"))
        echo(f"identifiers: reusing {len(shape_payload)} module shapes")
        return
    module_names = sorted(
        {
            f"{region.lower()}.{name}"
            for (_, region), names in STDNUM_MODULES_BY_KIND_REGION.items()
            for name in names
        }
    )
    echo(f"identifiers: probing {len(module_names)} stdnum modules for generation parameters")
    with mp.Pool(workers) as pool:
        probed = pool.map(_shape_job, [(name, seed) for name in module_names])
    shape_payload = {name: row for name, row in probed if row is not None}
    (out / SHAPES_FILE).write_text(json.dumps(shape_payload, indent=2, sort_keys=True), encoding="utf-8")
    ungeneratable = [name for name, row in probed if row is None]
    echo(f"identifiers: {len(shape_payload)}/{len(module_names)} generatable; skipped {ungeneratable}")


def _email_mix(out: Path, *, echo: Callable[[str], None]) -> None:
    """Slice the measured local-part reference for every domain the generator may draw."""
    echo("emails: slicing the measured name-to-address reference")
    domains = sorted(
        set(tables.GLOBAL_EMAIL_DOMAINS)
        | {domain for group in tables.EMAIL_DOMAINS_BY_REGION.values() for domain in group}
    )
    mix_payload = emails.build_email_mix(domains)
    (out / emails.EMAIL_MIX_FILENAME).write_text(json.dumps(mix_payload, indent=1, sort_keys=True), encoding="utf-8")
    echo(f"emails: {len(mix_payload['shape'])} (region, domain-class) cells over {len(domains)} domains")


def _name_source_label(summary: dict | None) -> str:
    """`name_registry:pl_pesel` when both pools share a source, `given|family` otherwise, `none` when uncovered."""
    if not summary:
        return "none"
    given, family = str(summary["given_source"]), str(summary["family_source"])
    return given if given == family else f"{given}|{family}"
