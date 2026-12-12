"""Download the gazetteer reference sets once and write them as offline artifacts under
``$PII_QUALITY_REFERENCE_DIR`` (default ``/data2/bartekmarek/PII_screp/reference``), so a slurm array never touches the network.

    python -m src.edit_regen.datagen.commands.fetch_pii_reference_data --what all

"""

from __future__ import annotations

import csv
import gzip
import io
import itertools
import json
import multiprocessing
import sys
import zipfile
from collections import defaultdict
from collections.abc import Iterator
from datetime import date
from pathlib import Path

import typer

from src.edit_regen.datagen.common.env import load_project_env

load_project_env()

from src.edit_regen.datagen.pii_quality import email_pattern_sources as sources  # noqa: E402
from src.edit_regen.datagen.pii_quality import email_patterns as patterns  # noqa: E402
from src.edit_regen.datagen.pii_quality.gazetteers import (  # noqa: E402
    CITIES,
    FAMILY_NAMES,
    GIVEN_NAMES,
    OCCUPATIONS,
    POSTAL_DIR,
    REFERENCE_DIR,
    build_set,
    fold,
    set_path,
)
from src.edit_regen.datagen.synth_profiles import name_registries  # noqa: E402

app = typer.Typer(add_completion=False)

SET_CHOICES = ("cities", "postal", "names", "names_registry", "occupations", "email_patterns")

GEONAMES_PLACES_URL = "https://download.geonames.org/export/dump/allCountries.zip"
GEONAMES_POSTAL_URL = "https://download.geonames.org/export/zip/allCountries.zip"
ONET_URL = "https://www.onetcenter.org/dl_files/database/db_29_0_text.zip"

DEBIAN_SOURCES_URL = "https://deb.debian.org/debian/dists/stable/main/source/Sources.xz"

# How often to persist partial counts, so a network failure 900 files in does not lose the run.
CHECKPOINT_EVERY = 50
PUBMED_RETRIES = 5
RETRY_BACKOFF_SECONDS = 5

# GeoNames main dump: tab-separated, no header. Only the four columns we read are named.
PLACE_NAME_COLUMN = 1
PLACE_ASCII_COLUMN = 2
PLACE_ALTERNATES_COLUMN = 3
PLACE_FEATURE_CLASS_COLUMN = 6
# Feature class P is "city, village, ...". A is administrative divisions, which we skip: a corpus
# annotating a region name as a CITY is a labeling question, not a gazetteer one.
POPULATED_PLACE_CLASS = "P"

# GeoNames postal dump columns.
POSTAL_COUNTRY_COLUMN = 0
POSTAL_CODE_COLUMN = 1
POSTAL_PLACE_COLUMN = 2

DOWNLOAD_DIR = REFERENCE_DIR / "_downloads"
PROGRESS_EVERY = 1_000_000


def _cache_name(url: str) -> str:
    """A cache filename keyed on the URL, not the basename: both GeoNames dumps are named `allCountries.zip`."""
    parts = url.rstrip("/").split("/")
    return "_".join(parts[-2:]) if len(parts) > 1 else parts[-1]


def _download(url: str, *, refresh: bool) -> Path:
    """Fetch a URL into the download cache, returning the local path."""
    import urllib.request

    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    target = DOWNLOAD_DIR / _cache_name(url)
    if target.exists() and not refresh:
        typer.echo(f"  cached {target.name} ({target.stat().st_size / 1e6:.0f} MB)")
        return target
    typer.echo(f"  downloading {url}")
    with (
        urllib.request.urlopen(url) as response,
        target.open("wb") as handle,
    ):  # noqa: S310
        while chunk := response.read(1 << 20):
            handle.write(chunk)
    typer.echo(f"  wrote {target.name} ({target.stat().st_size / 1e6:.0f} MB)")
    return target


def _zip_member_lines(archive: Path, suffix: str) -> Iterator[str]:
    """Stream the one member of a zip whose name ends in `suffix`."""
    with zipfile.ZipFile(archive) as bundle:
        names = [n for n in bundle.namelist() if n.endswith(suffix)]
        if not names:
            raise typer.BadParameter(
                f"{archive.name} contains no member ending in {suffix!r}"
            )
        with bundle.open(names[0]) as raw:
            for line in io.TextIOWrapper(raw, encoding="utf-8", errors="replace"):
                yield line


def _write_set(name: str, values: Iterator[str]) -> None:
    import numpy as np

    table = build_set(values)
    set_path(name).parent.mkdir(parents=True, exist_ok=True)
    np.save(set_path(name), table)
    typer.echo(
        f"  {name}: {table.size:,} entries, {set_path(name).stat().st_size / 1e6:.1f} MB"
    )


def _place_names(archive: Path) -> Iterator[str]:
    for index, line in enumerate(_zip_member_lines(archive, "allCountries.txt")):
        if index and index % PROGRESS_EVERY == 0:
            typer.echo(f"    {index:,} rows", err=True)
        columns = line.rstrip("\n").split("\t")
        if len(columns) <= PLACE_FEATURE_CLASS_COLUMN:
            continue
        if columns[PLACE_FEATURE_CLASS_COLUMN] != POPULATED_PLACE_CLASS:
            continue
        yield columns[PLACE_NAME_COLUMN]
        yield columns[PLACE_ASCII_COLUMN]
        # Alternate names carry the local-language spellings the non-English corpora need.
        for alternate in columns[PLACE_ALTERNATES_COLUMN].split(","):
            if alternate:
                yield alternate


def _classify_pubmed_file(name: str) -> tuple[str, dict[int, str] | None]:
    """One baseline file, retried with backoff, returning None only if it stayed unreadable.

    NCBI answers 503 under load, and dropping a file after immediate retries would bias the sample
    towards whatever the server was not busy serving.
    """
    import time

    for attempt in range(1, PUBMED_RETRIES + 1):
        try:
            return name, sources.classify_pairs(sources.pubmed_pairs(name))
        except OSError as error:
            typer.echo(f"    {name}: attempt {attempt} failed ({error!r})", err=True)
            if attempt < PUBMED_RETRIES:
                time.sleep(RETRY_BACKOFF_SECONDS * 2 ** (attempt - 1))
    return name, None


def _curated_names() -> tuple[set[str], set[str]]:
    """Every name in the normalized registers on disk and in the Faker locales the generator uses."""
    from src.edit_regen.datagen.synth_profiles import name_pools, tables

    given: set[str] = set()
    family: set[str] = set()
    for region in sorted(name_registries.available_regions()):
        given.update(name for name, _sex, _count in name_registries.read_registry(region, name_registries.KIND_GIVEN))
        family.update(name for name, _sex, _count in name_registries.read_registry(region, name_registries.KIND_FAMILY))
    locales = {
        component.partition(":")[2]
        for spec in tables.NAME_SOURCE_BY_REGION.values()
        for component in spec.split(name_pools.SOURCE_SEPARATOR)
        if component.startswith(f"{name_pools.SOURCE_FAKER}:")
    }
    for locale in sorted(locales):
        given.update(row.name for row in name_pools.faker_rows(locale, name_registries.KIND_GIVEN))
        family.update(row.name for row in name_pools.faker_rows(locale, name_registries.KIND_FAMILY))
    return given, family


def _build_name_registries(*, refresh: bool) -> None:
    """Download each register and reduce it to `names_registry/<CC>.<kind>.tsv`; the manifest records the versions."""
    typer.echo("official name registers (PESEL, INSEE, SCB, IBGE)")
    manifest: dict[str, object] = {"fetched": date.today().isoformat(), "regions": {}}
    for spec in name_registries.REGISTRY_SPECS:
        typer.echo(f"  {spec.region} ({spec.label})")
        files = {key: _download(url, refresh=refresh) for key, url in spec.url_by_key.items()}
        written = name_registries.write_registry(spec.region, spec.parse(files))
        typer.echo(f"    given {written[name_registries.KIND_GIVEN]:,}, family {written[name_registries.KIND_FAMILY]:,}")
        manifest["regions"][spec.region] = {  # type: ignore[index]
            "label": spec.label,
            "urls": dict(spec.url_by_key),
            "rows": written,
        }
    (name_registries.REGISTRY_DIR / name_registries.MANIFEST_FILE).write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )


def _build_cities(*, refresh: bool) -> None:
    typer.echo("cities (GeoNames populated places)")
    _write_set(CITIES, _place_names(_download(GEONAMES_PLACES_URL, refresh=refresh)))


def _build_postal(*, refresh: bool) -> None:
    """`postal/<CC>.tsv.gz`: one `code<TAB>place|place...` line per folded postcode, codes and places sorted."""
    typer.echo("postal codes (GeoNames)")
    archive = _download(GEONAMES_POSTAL_URL, refresh=refresh)
    places_by_code_by_country: dict[str, dict[str, set[str]]] = defaultdict(
        lambda: defaultdict(set)
    )
    for line in _zip_member_lines(archive, "allCountries.txt"):
        columns = line.rstrip("\n").split("\t")
        if len(columns) <= POSTAL_PLACE_COLUMN:
            continue
        country = columns[POSTAL_COUNTRY_COLUMN].upper()
        code = fold(columns[POSTAL_CODE_COLUMN])
        place = fold(columns[POSTAL_PLACE_COLUMN])
        if country and code and place:
            places_by_code_by_country[country][code].add(place)
    POSTAL_DIR.mkdir(parents=True, exist_ok=True)
    for country, places_by_code in sorted(places_by_code_by_country.items()):
        path = POSTAL_DIR / f"{country}.tsv.gz"
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            for code, places in sorted(places_by_code.items()):
                handle.write(f"{code}\t{'|'.join(sorted(places))}\n")
    typer.echo(
        f"  {len(places_by_code_by_country)} countries written to {POSTAL_DIR}"
    )


def _build_names() -> None:
    typer.echo("person names (names-dataset)")
    try:
        from names_dataset import NameDataset
    except ImportError:
        typer.echo(
            "  names-dataset is not installed; run `uv add --dev names-dataset`",
            err=True,
        )
        raise typer.Exit(1) from None
    dataset = NameDataset()
    # The official registers and curated lists the generator draws from are part of what "known" means;
    # without them the grade marks a PESEL surname SUSPECT because a social-network dump never saw it.
    extra_given, extra_family = _curated_names()
    typer.echo(f"  plus {len(extra_given):,} given / {len(extra_family):,} family names from registers and curated lists")
    _write_set(GIVEN_NAMES, itertools.chain(dataset.first_names, extra_given))
    _write_set(FAMILY_NAMES, itertools.chain(dataset.last_names, extra_family))


def _build_occupations(*, refresh: bool) -> None:
    typer.echo("occupations (O*NET)")
    archive = _download(ONET_URL, refresh=refresh)
    titles: list[str] = []
    for member, column in (
        ("Occupation Data.txt", "Title"),
        ("Alternate Titles.txt", "Alternate Title"),
    ):
        rows = csv.DictReader(_zip_member_lines(archive, member), delimiter="\t")
        titles.extend(row[column] for row in rows if row.get(column))
    _write_set(OCCUPATIONS, iter(titles))


def _classify_pubmed(table: sources.PatternTable, names: list[str], processes: int) -> None:
    """Fold every readable baseline file into `table`, checkpointing it every `CHECKPOINT_EVERY` files."""
    with multiprocessing.Pool(processes) as pool:
        for index, (name, classified) in enumerate(
            pool.imap_unordered(_classify_pubmed_file, names), start=1
        ):
            if classified is None:
                typer.echo(
                    f"    {name}: unreadable after {PUBMED_RETRIES} attempts, skipped",
                    err=True,
                )
                continue
            table.merge(classified)
            table.files_done.append(name)
            if index % CHECKPOINT_EVERY == 0:
                table.sources["pubmed"] = {
                    "files": len(table.files_done),
                    "pairs": len(table.classified),
                }
                table.write()
                typer.echo(
                    f"    {index}/{len(names)} files, {len(table.classified):,} pairs",
                    err=True,
                )


def _build_email_patterns(*, refresh: bool, max_files: int, processes: int) -> None:
    typer.echo("email patterns (PubMed author affiliations + Debian maintainers)")
    table = sources.PatternTable()

    typer.echo("  debian maintainers")
    debian = sources.classify_pairs(
        sources.debian_pairs(_download(DEBIAN_SOURCES_URL, refresh=refresh))
    )
    table.merge(debian)
    table.sources["debian"] = {"pairs": len(debian)}
    typer.echo(f"    {len(debian):,} distinct pairs")

    names = sources.pubmed_file_names()
    if max_files:
        names = names[-max_files:]
    typer.echo(
        f"  pubmed baseline: {len(names)} files over {processes} workers, none stored"
    )
    _classify_pubmed(table, names, processes)
    table.sources["pubmed"] = {
        "files": len(table.files_done),
        "pairs": len(table.classified) - len(debian),
    }
    table.write()
    totals = table.as_dict()["totals"]
    typer.echo(f"  {sum(totals.values()):,} pairs over {len(totals)} regions")  # type: ignore[union-attr]
    typer.echo(f"  wrote {patterns.reference_path()}")


@app.command()
def main(
    what: str = typer.Option("all", help=f"all | {' | '.join(SET_CHOICES)}"),
    refresh: bool = typer.Option(
        False, help="Re-download even if the file is already cached."
    ),
    max_files: int = typer.Option(
        0, help="email_patterns: cap the PubMed files read (0 = all)."
    ),
    processes: int = typer.Option(
        8,
        help="email_patterns: parallel PubMed readers. NCBI answers 503 much above this.",
    ),
) -> None:
    """Build the reference sets under $PII_QUALITY_REFERENCE_DIR."""
    selected = set(SET_CHOICES) if what == "all" else {what}
    unknown = selected - set(SET_CHOICES)
    if unknown:
        raise typer.BadParameter(f"unknown set(s): {sorted(unknown)}")
    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    typer.echo(f"reference dir: {REFERENCE_DIR}")

    # In `SET_CHOICES` order.
    if "cities" in selected:
        _build_cities(refresh=refresh)
    if "postal" in selected:
        _build_postal(refresh=refresh)
    if "names" in selected:
        _build_names()
    if "names_registry" in selected:
        _build_name_registries(refresh=refresh)
    if "occupations" in selected:
        _build_occupations(refresh=refresh)
    if "email_patterns" in selected:
        _build_email_patterns(refresh=refresh, max_files=max_files, processes=processes)
    typer.echo("done")


if __name__ == "__main__":
    sys.exit(app())
