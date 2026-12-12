"""Offline construction of the resource pack the generator reads.

Everything expensive happens here once. The pack is Arrow IPC rather than Python containers so
forked workers share it through the page cache instead of copying on refcount writes.
"""

from __future__ import annotations

import io
import json
import zipfile
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.feather as feather

from ..common.value_patterns import ZIPCODE_RE
from ..pii_quality import gazetteers
from ..pii_quality.checks.geo import ZIP_PATTERN_BY_REGION
from . import name_pools, tables
from .constants import MIN_NAME_POOL
from .phones import capacity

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
MANIFEST_FILE = "manifest.json"

NAME_SEX_COLUMN = "sex"
NAME_WEIGHT_COLUMN = "weight"
NAME_SOURCE_COLUMN = "source"


def _downloads_dir() -> Path:
    return gazetteers.REFERENCE_DIR / "_downloads"


def _zip_member_lines(archive: Path, suffix: str) -> Iterator[str]:
    """Stream the one member of a zip whose name ends in `suffix`."""
    with zipfile.ZipFile(archive) as bundle:
        names = [name for name in bundle.namelist() if name.endswith(suffix)]
        if not names:
            raise FileNotFoundError(f"{archive.name} has no member ending in {suffix!r}")
        with bundle.open(names[0]) as raw:
            yield from io.TextIOWrapper(raw, encoding="utf-8", errors="replace")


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
    for line in _zip_member_lines(archive, "allCountries.txt"):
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
        # `_zip_member_lines` is a generator, so its `FileNotFoundError` surfaces inside the loop, not at the call.
        try:
            for index, line in enumerate(_zip_member_lines(source, member)):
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


def write_capabilities(pack_dir: Path, payload: Mapping[str, object]) -> None:
    (pack_dir / CAPABILITIES_FILE).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def write_phones(pack_dir: Path, prefixes_by_region: Mapping[str, Sequence[str]]) -> None:
    payload = {region: list(prefixes) for region, prefixes in sorted(prefixes_by_region.items())}
    (pack_dir / PHONES_FILE).write_text(json.dumps(payload, indent=0, sort_keys=True), encoding="utf-8")


def phone_capacity(prefixes_by_region: Mapping[str, Sequence[str]]) -> dict[str, int]:
    return {region: capacity(prefixes) for region, prefixes in prefixes_by_region.items()}


def postal_regions_on_disk() -> tuple[str, ...]:
    """Countries the validator has a postal registry for -- the outer bound on geographic coverage."""
    if not gazetteers.POSTAL_DIR.exists():
        return ()
    return tuple(sorted(path.name.split(".")[0].upper() for path in gazetteers.POSTAL_DIR.glob("*.tsv.gz")))

