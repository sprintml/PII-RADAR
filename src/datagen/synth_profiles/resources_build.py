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
from . import documents, emails, name_pools, tables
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
# O*NET text dump members; the title is the second column of both.
ONET_TITLE_MEMBERS = ("Occupation Data.txt", "Alternate Titles.txt")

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
        if city is not None:
            yield region, postcode, city, columns[POSTAL_ADMIN1].strip()


def _clear_feathers(out_dir: Path) -> None:
    """A stale file from an earlier build would keep feeding values the current filters reject."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("*.feather"):
        stale.unlink()


def build_geo_tables(pack_dir: Path, *, archive: Path | None = None) -> dict[str, int]:
    """Write one Arrow table of `(postcode, city, state)` per country and return the row counts.

    Rows are deduplicated on `(postcode, city)`, keeping the first, so the city draw is not biased toward
    multi-entry places.
    """
    out_dir = pack_dir / GEO_DIR
    _clear_feathers(out_dir)
    state_by_key_by_region: dict[str, dict[tuple[str, str], str]] = {}
    for region, postcode, city, state in iter_postal_rows(archive or (_downloads_dir() / "zip_allCountries.zip")):
        state_by_key_by_region.setdefault(region, {}).setdefault((postcode, city), state)
    counts = {}
    for region in sorted(state_by_key_by_region):
        rows = state_by_key_by_region[region]
        table = pa.table(
            {
                "postcode": pa.array([postcode for postcode, _ in rows], pa.string()),
                "city": pa.array([city for _, city in rows], pa.string()),
                "state": pa.array(list(rows.values()), pa.string()),
            }
        )
        feather.write_feather(table, out_dir / f"{region}.feather", compression="uncompressed")
        counts[region] = len(rows)
    return counts


def _name_table(column: str, rows: Sequence[name_pools.NameRow], source: str) -> pa.Table:
    return pa.table(
        {
            column: pa.array([row.name for row in rows], pa.string()),
            NAME_SEX_COLUMN: pa.array([row.sex for row in rows], pa.string()),
            NAME_WEIGHT_COLUMN: pa.array([row.weight for row in rows], pa.float64()),
            NAME_SOURCE_COLUMN: pa.array([source] * len(rows), pa.string()),
        }
    )


def build_name_pools(pack_dir: Path, *, regions: Sequence[str]) -> dict[str, dict[str, object]]:
    """Write weighted `given` and `family` pools per country and return, per region, the sizes and source labels.

    The source policy is `name_pools.source_spec_for`; every pool is cleaned the same way regardless of source.
    """
    from names_dataset import NameDataset

    dataset = NameDataset()
    covered = frozenset(dataset.get_country_codes(alpha_2=True))
    out_dir = pack_dir / NAMES_DIR
    _clear_feathers(out_dir)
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
        for kind in ("given", "family"):
            table = _name_table(kind, getattr(pool, kind), getattr(pool, f"{kind}_source"))
            feather.write_feather(table, out_dir / f"{region}.{kind}.feather", compression="uncompressed")
        summary[region] = {
            "given": len(pool.given),
            "family": len(pool.family),
            "given_source": pool.given_source,
            "family_source": pool.family_source,
            "script_relaxed": pool.script_relaxed,
        }
    return summary


def build_occupations(pack_dir: Path, *, archive: Path | None = None) -> int:
    """O*NET titles, which `textlike` checks English records against."""
    source = archive or (_downloads_dir() / "database_db_29_0_text.zip")
    titles: set[str] = set()
    for member in ONET_TITLE_MEMBERS:
        # `zip_member_lines` is a generator, so its `FileNotFoundError` surfaces inside the loop, not at the call.
        try:
            for index, line in enumerate(zip_member_lines(source, member)):
                columns = line.rstrip("\n").split("\t")
                if index and len(columns) > 1 and columns[1].strip():
                    titles.add(columns[1].strip())
        except FileNotFoundError:
            continue
    ordered = sorted(titles)
    table = pa.table({"title": pa.array(ordered, pa.string())})
    feather.write_feather(table, pack_dir / OCCUPATIONS_FILE, compression="uncompressed")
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


def _shape_job(args: tuple[str, int]) -> tuple[str, dict | None]:
    module_name, seed = args
    shape = documents.probe_module_shape(module_name, seed=seed)
    return module_name, None if shape is None else documents.shapes_as_dict({module_name: shape})[module_name]


def build_pack(
    out: Path, *, seed: int, workers: int, prefix_limit: int, skip_geo: bool, skip_phones: bool, skip_shapes: bool,
    echo: Callable[[str], None] = print,
) -> None:  # fmt: skip
    """Build every table the generator needs, then print the per-country capability report.

    Each `skip_*` reuses that table when the pack already has it (a reused geo table reports 0 rows, the count
    is not stored); the rest is always rebuilt.
    """
    if skip_geo and (out / GEO_DIR).exists():
        counts_by_region = {path.stem: 0 for path in (out / GEO_DIR).glob("*.feather")}
        echo(f"geo: reusing {len(counts_by_region)} country tables")
    else:
        echo("geo: streaming the GeoNames postal dump (a few minutes)")
        counts_by_region = build_geo_tables(out)
        echo(f"geo: {len(counts_by_region)} countries, {sum(counts_by_region.values()):,} usable rows")
    regions = sorted(set(postal_regions_on_disk()) | set(counts_by_region))
    echo(f"regions: {len(regions)} with a postal registry on disk")

    echo("names: building per-country pools (registers, curated lists, names-dataset fallback)")
    name_summary = build_name_pools(out, regions=regions)
    echo(f"names: {len(name_summary)} countries covered")

    if skip_phones and (out / PHONES_FILE).exists():
        prefixes_by_region = json.loads((out / PHONES_FILE).read_text(encoding="utf-8"))
        echo(f"phones: reusing {len(prefixes_by_region)} region tables")
    else:
        echo(f"phones: verifying prefixes exhaustively on {workers} processes")
        results = build_prefix_tables(regions, seed=seed, limit=prefix_limit, processes=workers)
        prefixes_by_region = {region: prefixes for region, prefixes in results if prefixes}
        write_phones(out / PHONES_FILE, prefixes_by_region)
        echo(f"phones: {len(prefixes_by_region)} regions verified")

    # Probe every `stdnum` module the validator applies for the shape it can be generated in.
    if skip_shapes and (out / SHAPES_FILE).exists():
        echo(f"identifiers: reusing {len(json.loads((out / SHAPES_FILE).read_text(encoding='utf-8')))} module shapes")
    else:
        modules = STDNUM_MODULES_BY_KIND_REGION.items()
        module_names = sorted({f"{region.lower()}.{name}" for (_, region), names in modules for name in names})
        echo(f"identifiers: probing {len(module_names)} stdnum modules for generation parameters")
        with mp.Pool(workers) as pool:
            probed = pool.map(_shape_job, [(name, seed) for name in module_names])
        shape_payload = {name: row for name, row in probed if row is not None}
        (out / SHAPES_FILE).write_text(json.dumps(shape_payload, indent=2, sort_keys=True), encoding="utf-8")
        ungeneratable = [name for name, row in probed if row is None]
        echo(f"identifiers: {len(shape_payload)}/{len(module_names)} generatable; skipped {ungeneratable}")

    echo("occupations: reading the O*NET dump")
    echo(f"occupations: {build_occupations(out):,} titles")

    # Slice the measured local-part reference for every domain the generator may draw.
    echo("emails: slicing the measured name-to-address reference")
    regional_domains = {domain for group in tables.EMAIL_DOMAINS_BY_REGION.values() for domain in group}
    domains = sorted(set(tables.GLOBAL_EMAIL_DOMAINS) | regional_domains)
    mix_payload = emails.build_email_mix(domains)
    (out / emails.EMAIL_MIX_FILENAME).write_text(json.dumps(mix_payload, indent=1, sort_keys=True), encoding="utf-8")
    echo(f"emails: {len(mix_payload['shape'])} (region, domain-class) cells over {len(domains)} domains")

    capability_by_region = {}
    for region in regions:
        summary = name_summary.get(region, {})
        # `name_registry:pl_pesel` when both pools share a source, `given|family` otherwise, `none` when uncovered.
        if summary:
            given, family = str(summary["given_source"]), str(summary["family_source"])
            name_source = given if given == family else f"{given}|{family}"
        else:
            name_source = "none"
        capability_by_region[region] = {
            "postcodes": counts_by_region.get(region, 0),
            "names": min(int(summary.get("given", 0)), int(summary.get("family", 0))),  # type: ignore[call-overload]
            "name_source": name_source,
            "phone_capacity": capacity(prefixes_by_region.get(region, [])),
            "language": tables.LANGUAGE_BY_REGION.get(region, "en"),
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
