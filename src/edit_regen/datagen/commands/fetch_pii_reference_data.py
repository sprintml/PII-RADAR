"""Download the gazetteer reference sets once and write them as offline artifacts under
``$PII_QUALITY_REFERENCE_DIR`` (default ``/data2/bartekmarek/PII_screp/reference``), so a slurm array never touches the network.

    python -m src.edit_regen.datagen.commands.fetch_pii_reference_data --what all

"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import itertools
import json
import lzma
import multiprocessing
import re
import sys
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterator
from datetime import date
from pathlib import Path

import typer

from src.edit_regen.datagen.common.env import load_project_env

load_project_env()

from src.edit_regen.datagen.common.countries import region_from_country_name  # noqa: E402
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

PUBMED_BASELINE_URL = "https://ftp.ncbi.nlm.nih.gov/pubmed/baseline/"
DEBIAN_SOURCES_URL = "https://deb.debian.org/debian/dists/stable/main/source/Sources.xz"

PUBMED_FILE_RE = re.compile(r"pubmed\d+n\d+\.xml\.gz")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
# NLM appends `Electronic address: ...` after the country, so it must be stripped before the place is read.
ELECTRONIC_ADDRESS_RE = re.compile(r"\bElectronic address\s*:.*$", re.IGNORECASE)
DEBIAN_MAINTAINER_RE = re.compile(r"^(?:Maintainer|Uploaders):\s*(.+)$")
DEBIAN_PAIR_RE = re.compile(r"([^,<]+?)\s*<([^>]+@[^>]+)>")

PUBMED_COUNTRY_ALIASES = {
    "pr china": "CN",
    "p.r. china": "CN",
    "p. r. china": "CN",
    "prchina": "CN",
    "people's republic of china": "CN",
    "peoples republic of china": "CN",
    "mainland china": "CN",
    "republic of korea": "KR",
    "korea": "KR",
    "south korea": "KR",
    "republic of china": "TW",
    "the netherlands": "NL",
    "holland": "NL",
    "usa": "US",
    "u.s.a": "US",
    "u.s.a.": "US",
    "united states of america": "US",
    "uk": "GB",
    "u.k": "GB",
    "u.k.": "GB",
    "england": "GB",
    "scotland": "GB",
    "wales": "GB",
    "northern ireland": "GB",
    "great britain": "GB",
    "russia": "RU",
    "russian federation": "RU",
    "iran": "IR",
    "vietnam": "VN",
    "viet nam": "VN",
    "taiwan": "TW",
    "hong kong": "HK",
    "macau": "MO",
    "macao": "MO",
    "czech republic": "CZ",
    "czechia": "CZ",
    "republic of ireland": "IE",
    "turkiye": "TR",
    "türkiye": "TR",
    "turkey": "TR",
    "republic of singapore": "SG",
    "kingdom of saudi arabia": "SA",
    "uae": "AE",
    "united arab emirates": "AE",
    "bolivia": "BO",
    "venezuela": "VE",
    "tanzania": "TZ",
    "syria": "SY",
    "moldova": "MD",
    "brunei": "BN",
    "laos": "LA",
    "ivory coast": "CI",
    "cote d'ivoire": "CI",
    "democratic republic of congo": "CD",
    "republic of congo": "CG",
}

# How often to persist partial counts, so a network failure 900 files in does not lose the run.
CHECKPOINT_EVERY = 50
PUBMED_RETRIES = 5
RETRY_BACKOFF_SECONDS = 5
# Longer than any country name; a longer chunk is a department, not a place.
MAX_COUNTRY_NAME = 40
CCTLD_LENGTH = 2
# Real country codes sold as generic domains worldwide, so they say nothing about location.
VANITY_CCTLDS = frozenset(
    {
        "me",
        "io",
        "co",
        "tv",
        "cc",
        "ai",
        "ly",
        "sh",
        "gg",
        "to",
        "is",
        "st",
        "am",
        "fm",
        "ws",
    }
)

# GeoNames main dump: tab-separated, no header. Only the four columns we read are named.
PLACE_NAME_COLUMN = 1
PLACE_ASCII_COLUMN = 2
PLACE_ALTERNATES_COLUMN = 3
PLACE_FEATURE_CLASS_COLUMN = 6
# Feature class P is "city, village, ...". A is administrative divisions, which we skip: a corpus
# annotating a region name as a CITY is a labelling question, not a gazetteer one.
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


def _region_for(candidate: str) -> str | None:
    text = candidate.strip().strip(".,;:").strip()
    if not text or len(text) > MAX_COUNTRY_NAME:
        return None
    return PUBMED_COUNTRY_ALIASES.get(text.casefold()) or region_from_country_name(text)


def _region_from_cctld(address: str) -> str | None:
    """The country a domain's ccTLD names, or None when the suffix does not name one.

    `region_from_country_name` validates the two letters against ISO-3166, so `.uk` and `.eu` resolve to
    nothing rather than a fabricated region; the vanity ccTLDs are excluded separately so `.io` does not
    place a British university in the Indian Ocean Territory.
    """
    suffix = patterns.domain_of(address).rsplit(".", 1)[-1].lower()
    if len(suffix) != CCTLD_LENGTH or not suffix.isalpha() or suffix in VANITY_CCTLDS:
        return None
    return "GB" if suffix == "uk" else region_from_country_name(suffix.upper())


def _country_from_affiliation(affiliation: str, address: str) -> str | None:
    """The alpha-2 region an affiliation names, or the one its email domain implies.

    The last comma-separated component is tried first (after stripping the appended address), then the trailing
    words of comma-free affiliations. The ccTLD is the last resort because it says nothing about the local
    part, so it cannot circularly influence the shape distribution it conditions.
    """
    text = EMAIL_RE.sub("", ELECTRONIC_ADDRESS_RE.sub("", affiliation)).strip()
    for chunk in reversed(text.split(",")[-3:]):
        region = _region_for(chunk)
        if region:
            return region
    words = text.strip(".,;: ").split()
    for size in (1, 2, 3):
        if len(words) >= size:
            region = _region_for(" ".join(words[-size:]))
            if region:
                return region
    return _region_from_cctld(address)


def _pubmed_file_names() -> list[str]:
    """The baseline file list, read from the directory index because NLM changes the year prefix annually."""
    import urllib.request

    with urllib.request.urlopen(PUBMED_BASELINE_URL) as response:  # noqa: S310
        index = response.read().decode("utf-8", errors="replace")
    return sorted(set(PUBMED_FILE_RE.findall(index)))


def _pubmed_pairs(name: str) -> Iterator[tuple[str, str, str | None]]:
    """Stream one baseline file straight from HTTP, yielding (name, address, region).

    Nothing is written to disk, so no raw record about a person survives the build. Only addresses on
    exactly one author of an article are kept: a corresponding author's address is often copied into every
    co-author's affiliation, which would pair it with a dozen unrelated names.
    """
    import urllib.request
    from xml.etree import ElementTree

    url = f"{PUBMED_BASELINE_URL}{name}"
    with urllib.request.urlopen(url) as response:  # noqa: S310
        with gzip.GzipFile(fileobj=response) as stream:
            for _, element in ElementTree.iterparse(stream, events=("end",)):
                if element.tag != "PubmedArticle":
                    continue
                found: list[tuple[str, str, str]] = []
                for author in element.iter("Author"):
                    fore = author.findtext("ForeName")
                    last = author.findtext("LastName")
                    if not fore or not last:
                        continue
                    for affiliation in author.iter("Affiliation"):
                        text = affiliation.text or ""
                        for address in EMAIL_RE.findall(text):
                            # The ForeName/LastName labelling is discarded because the corpora carry
                            # only a single name string, so both sides of the comparison must be
                            # classified by the same positional rule.
                            found.append((f"{fore} {last}", address.rstrip("."), text))
                occurrences = Counter(address for _, address, _ in found)
                for person, address, affiliation in found:
                    if occurrences[address] == 1:
                        yield person, address, _country_from_affiliation(
                            affiliation, address
                        )
                element.clear()


def _debian_pairs(archive: Path) -> Iterator[tuple[str, str, str | None]]:
    """Maintainer and uploader fields from the Debian source index. Country from ccTLD only."""
    for line in lzma.open(archive, "rt", encoding="utf-8", errors="replace"):
        match = DEBIAN_MAINTAINER_RE.match(line)
        if not match:
            continue
        for person, address in DEBIAN_PAIR_RE.findall(match.group(1)):
            person = person.strip().strip('"')
            if " " not in person:
                continue
            yield person, address.strip(), _region_from_cctld(address)


def _classified(pairs: Iterator[tuple[str, str, str | None]]) -> dict[int, str]:
    """Classify pairs, keyed by person so duplicates collapse across the whole corpus.

    PubMed's baseline is cut chronologically, so a prolific author turns up in dozens of chunks and counting
    each appearance would let a few thousand people dominate a population distribution. The key is a hash
    and the value carries no name, only the pattern the pair fell into.
    """
    classified: dict[int, str] = {}
    for person, address, region in pairs:
        # An unresolved country still counts towards the pooled distribution, which is the fallback
        # for every country the reference covers too thinly to score on its own.
        code = region or "XX"
        pattern = patterns.classify(person, address)
        classified[_person_key(person, address)] = "\t".join(
            (
                pattern.cell(code),
                f"{code}|{pattern.domain_class}|{pattern.decoration.key()}",
                code,
            )
        )
    return classified


def _person_key(person: str, address: str) -> int:
    """A stable identity key. `hash()` is salted per process, which would break pooled dedup."""
    material = f"{patterns.fold(person)}\0{address.lower()}".encode()
    return int.from_bytes(hashlib.blake2b(material, digest_size=8).digest(), "big")


def _classify_pubmed_file(name: str) -> tuple[str, dict[int, str] | None]:
    """One baseline file, retried with backoff, returning None only if it stayed unreadable.

    NCBI answers 503 under load, and dropping a file after immediate retries would bias the sample
    towards whatever the server was not busy serving.
    """
    import time

    for attempt in range(1, PUBMED_RETRIES + 1):
        try:
            return name, _classified(_pubmed_pairs(name))
        except OSError as error:
            typer.echo(f"    {name}: attempt {attempt} failed ({error!r})", err=True)
            if attempt < PUBMED_RETRIES:
                time.sleep(RETRY_BACKOFF_SECONDS * 2 ** (attempt - 1))
    return name, None


class _PatternTable:
    """The three count tables, folded from the per-file classifications."""

    def __init__(self) -> None:
        self.sources: dict[str, dict[str, int]] = {}
        self.files_done: list[str] = []
        self.classified: dict[int, str] = {}

    def merge(self, classified: dict[int, str]) -> None:
        self.classified.update(classified)

    def _counters(self) -> tuple[Counter, Counter, Counter, Counter]:
        shape: Counter = Counter()
        decoration: Counter = Counter()
        totals: Counter = Counter()
        for packed in self.classified.values():
            cell, decoration_key, code = packed.split("\t")
            shape[cell] += 1
            decoration[decoration_key] += 1
            totals[code] += 1
        domain: Counter = Counter()
        for cell, count in shape.items():
            code, _, rest = cell.partition("|")
            domain[f"{code}|{rest.partition('|')[0]}"] += count
        return shape, decoration, domain, totals

    def as_dict(self) -> dict[str, object]:
        shape, decoration, domain, totals = self._counters()
        return {
            "built": date.today().isoformat(),
            "sources": self.sources,
            "files_done": sorted(self.files_done),
            "shape": dict(shape),
            "decoration": dict(decoration),
            "domain": dict(domain),
            "totals": dict(totals),
        }


def _write_pattern_table(table: _PatternTable) -> None:
    path = patterns.reference_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(table.as_dict(), indent=1, sort_keys=True), encoding="utf-8"
    )


def _curated_names() -> tuple[set[str], set[str]]:
    """Every name in the normalised registers on disk and in the Faker locales the generator uses."""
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


def _fetch_name_registries(*, refresh: bool) -> None:
    """Download each register and reduce it to `names_registry/<CC>.<kind>.tsv`; the manifest records the versions."""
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

    if "cities" in selected:
        typer.echo("cities (GeoNames populated places)")
        _write_set(
            CITIES, _place_names(_download(GEONAMES_PLACES_URL, refresh=refresh))
        )

    if "postal" in selected:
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

    if "names" in selected:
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

    if "names_registry" in selected:
        typer.echo("official name registers (PESEL, INSEE, SCB, IBGE)")
        _fetch_name_registries(refresh=refresh)

    if "occupations" in selected:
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

    if "email_patterns" in selected:
        typer.echo("email patterns (PubMed author affiliations + Debian maintainers)")
        table = _PatternTable()

        typer.echo("  debian maintainers")
        debian = _classified(
            _debian_pairs(_download(DEBIAN_SOURCES_URL, refresh=refresh))
        )
        table.merge(debian)
        table.sources["debian"] = {"pairs": len(debian)}
        typer.echo(f"    {len(debian):,} distinct pairs")

        names = _pubmed_file_names()
        if max_files:
            names = names[-max_files:]
        typer.echo(
            f"  pubmed baseline: {len(names)} files over {processes} workers, none stored"
        )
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
                    _write_pattern_table(table)
                    typer.echo(
                        f"    {index}/{len(names)} files, {len(table.classified):,} pairs",
                        err=True,
                    )
        table.sources["pubmed"] = {
            "files": len(table.files_done),
            "pairs": len(table.classified) - len(debian),
        }
        _write_pattern_table(table)
        totals = table.as_dict()["totals"]
        typer.echo(f"  {sum(totals.values()):,} pairs over {len(totals)} regions")  # type: ignore[union-attr]
        typer.echo(f"  wrote {patterns.reference_path()}")

    typer.echo("done")


if __name__ == "__main__":
    sys.exit(app())
