"""Official name registers, normalized once into `reference/names_registry/<CC>.<kind>.tsv`.

Each register ships in its own shape (PESEL CSVs per sex, INSEE zips with per-year or per-decade
columns, one SCB workbook, the IBGE ranking API), so the fetch step reduces them all to one
three-column table, `name  sex  count`, and the pack builder never sees the originals. Names are
written title-cased because the registers are upper-case throughout.
"""

from __future__ import annotations

import csv
import io
import json
import zipfile
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from ..pii_quality.gazetteers import REFERENCE_DIR

REGISTRY_DIR = REFERENCE_DIR / "names_registry"
MANIFEST_FILE = "manifest.json"

KIND_GIVEN = "given"
KIND_FAMILY = "family"
SEX_FEMALE = "female"
SEX_MALE = "male"
SEX_ANY = "any"

# One normalized row: which pool it feeds, the name as it will be emitted, the sex it is recorded under, bearers.
RegistryRow = tuple[str, str, str, int]

PESEL_GIVEN_MALE_URL = (
    "https://api.dane.gov.pl/resources/1159669,lista-imion-meskich-w-rejestrze-pesel-stan-na-20012026-imie-pierwsze/csv"
)
PESEL_GIVEN_FEMALE_URL = (
    "https://api.dane.gov.pl/resources/1159670,lista-imion-zenskich-w-rejestrze-pesel-stan-na-20012026-imie-pierwsze/csv"
)
PESEL_FAMILY_MALE_URL = "https://api.dane.gov.pl/resources/63886,nazwiska-meskie-stan-na-2025-01-22/csv"
PESEL_FAMILY_FEMALE_URL = "https://api.dane.gov.pl/resources/63883,nazwiska-zenskie-stan-na-2025-01-22/csv"
INSEE_GIVEN_URL = "https://www.insee.fr/fr/statistiques/fichier/8595130/prenoms-2025-nat_csv.zip"
INSEE_FAMILY_URL = "https://www.insee.fr/fr/statistiques/fichier/3536630/noms2008nat_txt.zip"
SCB_URL = (
    "https://www.scb.se/contentassets/9fe7dbb460994c72b835163dbc491ef9/"
    "namn-med-minst-tva-barare-31-december-2022.xlsx"
)
IBGE_RANKING_URL = "https://servicodados.ibge.gov.br/api/v1/censos/nomes/ranking?qtd={count}&sexo={sex}"
IBGE_RANKING_SIZE = 5000

# INSEE aggregates every rare spelling under one sentinel row per file.
INSEE_RARE_SENTINEL = "_PRENOMS_RARES"
INSEE_FAMILY_SENTINEL = "AUTRES NOMS"
# SCB's workbook: the sheets that hold the name people go by (not every registered forename) and the surnames.
SCB_SHEET_SEX = (("Tilltalsnamn kvinnor", SEX_FEMALE), ("Tilltalsnamn män", SEX_MALE))
SCB_FAMILY_SHEET = "Efternamn"


def title_case(name: str) -> str:
    """`KOWALSKA-NOWAK` -> `Kowalska-Nowak`, `O'NEILL` -> `O'Neill`; registers are upper-case throughout."""
    return name.strip().title()


def _read_csv(path: Path, *, delimiter: str = ",") -> Iterator[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle, delimiter=delimiter)


def zip_member_lines(archive: Path, suffix: str) -> Iterator[str]:
    """Stream the lines of the one member of a zip whose name ends in `suffix`."""
    with zipfile.ZipFile(archive) as bundle:
        names = [name for name in bundle.namelist() if name.endswith(suffix)]
        if not names:
            raise FileNotFoundError(f"{archive.name} has no member ending in {suffix!r}")
        with bundle.open(names[0]) as raw:
            yield from io.TextIOWrapper(raw, encoding="utf-8", errors="replace")


def _counted(path: Path, name_column: str, count_column: str, *, delimiter: str = ",") -> Iterator[tuple[str, int]]:
    for row in _read_csv(path, delimiter=delimiter):
        name, count = row.get(name_column, ""), row.get(count_column, "")
        if name and count.isdigit():
            yield title_case(name), int(count)


def pesel_rows(files: Mapping[str, Path]) -> Iterator[RegistryRow]:
    """PESEL first names (`IMIĘ_PIERWSZE,PŁEĆ,LICZBA_WYSTĄPIEŃ`) and surnames (`Nawisko aktualne,Liczba`), per sex."""
    for key, sex in (("given_female", SEX_FEMALE), ("given_male", SEX_MALE)):
        for name, count in _counted(files[key], "IMIĘ_PIERWSZE", "LICZBA_WYSTĄPIEŃ"):
            yield KIND_GIVEN, name, sex, count
    for key, sex in (("family_female", SEX_FEMALE), ("family_male", SEX_MALE)):
        for name, count in _counted(files[key], "Nawisko aktualne", "Liczba"):
            yield KIND_FAMILY, name, sex, count


def insee_rows(files: Mapping[str, Path]) -> Iterator[RegistryRow]:
    """INSEE prénoms (`sexe;prenom;periode;valeur;rang`, summed over years) and noms (per-decade columns, summed)."""
    given: Counter[tuple[str, str]] = Counter()
    for row in csv.DictReader(zip_member_lines(files["given"], ".csv"), delimiter=";"):
        name = row.get("prenom", "")
        if not name or name == INSEE_RARE_SENTINEL or not row.get("valeur", "").isdigit():
            continue
        sex = SEX_MALE if row.get("sexe") == "1" else SEX_FEMALE
        given[(title_case(name), sex)] += int(row["valeur"])
    for (name, sex), count in given.items():
        yield KIND_GIVEN, name, sex, count
    for row in csv.DictReader(zip_member_lines(files["family"], ".txt"), delimiter="\t"):
        name = row.get("NOM", "")
        count = sum(int(value) for key, value in row.items() if key != "NOM" and value and value.isdigit())
        if name and count and name != INSEE_FAMILY_SENTINEL:
            yield KIND_FAMILY, title_case(name), SEX_ANY, count


def _scb_sheet(workbook: object, title: str) -> Iterator[tuple[str, int]]:
    """`(name, bearers)` from one SCB sheet; the table starts after a header row naming the sheet's kind."""
    sheet = workbook[title]  # type: ignore[index]
    started = False
    for row in sheet.iter_rows(values_only=True):
        if not started:
            started = bool(row) and row[0] in (SCB_FAMILY_SHEET, "Tilltalsnamn", "Förnamn")
            continue
        if not row or row[0] is None or row[1] is None:
            continue
        try:
            yield title_case(str(row[0])), int(row[1])
        except (TypeError, ValueError):
            continue


def scb_rows(files: Mapping[str, Path]) -> Iterator[RegistryRow]:
    """SCB's whole-population workbook: call names per sex, and surnames."""
    import openpyxl

    workbook = openpyxl.load_workbook(files["workbook"], read_only=True)
    for title, sex in SCB_SHEET_SEX:
        for name, count in _scb_sheet(workbook, title):
            yield KIND_GIVEN, name, sex, count
    for name, count in _scb_sheet(workbook, SCB_FAMILY_SHEET):
        yield KIND_FAMILY, name, SEX_ANY, count


def ibge_rows(files: Mapping[str, Path]) -> Iterator[RegistryRow]:
    """IBGE census ranking (`nome`, `freq`, `sexo`), given names only."""
    for key, sex in (("given_female", SEX_FEMALE), ("given_male", SEX_MALE)):
        for entry in json.loads(files[key].read_text(encoding="utf-8")):
            name, count = entry.get("nome", ""), entry.get("freq", 0)
            if name and isinstance(count, int) and count > 0:
                yield KIND_GIVEN, title_case(name), sex, count


@dataclass(frozen=True)
class RegistrySpec:
    """One country's register: the files to fetch, keyed by role, and the parser that normalizes them."""

    region: str
    label: str
    url_by_key: Mapping[str, str]
    parse: Callable[[Mapping[str, Path]], Iterator[RegistryRow]]


REGISTRY_SPECS: tuple[RegistrySpec, ...] = (
    RegistrySpec(
        region="PL",
        label="pl_pesel",
        url_by_key={
            "given_male": PESEL_GIVEN_MALE_URL,
            "given_female": PESEL_GIVEN_FEMALE_URL,
            "family_male": PESEL_FAMILY_MALE_URL,
            "family_female": PESEL_FAMILY_FEMALE_URL,
        },
        parse=pesel_rows,
    ),
    RegistrySpec(
        region="FR",
        label="fr_insee",
        url_by_key={"given": INSEE_GIVEN_URL, "family": INSEE_FAMILY_URL},
        parse=insee_rows,
    ),
    RegistrySpec(region="SE", label="se_scb", url_by_key={"workbook": SCB_URL}, parse=scb_rows),
    RegistrySpec(
        region="BR",
        label="br_ibge",
        url_by_key={
            "given_female": IBGE_RANKING_URL.format(count=IBGE_RANKING_SIZE, sex="F"),
            "given_male": IBGE_RANKING_URL.format(count=IBGE_RANKING_SIZE, sex="M"),
        },
        parse=ibge_rows,
    ),
)
SPEC_BY_REGION = {spec.region: spec for spec in REGISTRY_SPECS}


def registry_path(region: str, kind: str, *, registry_dir: Path | None = None) -> Path:
    """`registry_dir` is resolved at call time so tests can point the module elsewhere."""
    return (registry_dir or REGISTRY_DIR) / f"{region}.{kind}.tsv"


def write_registry(region: str, rows: Iterator[RegistryRow], *, registry_dir: Path | None = None) -> dict[str, int]:
    """Write `<CC>.given.tsv` and `<CC>.family.tsv` (`name\\tsex\\tcount`, counts merged per name and sex)."""
    count_by_key: dict[str, Counter[tuple[str, str]]] = {KIND_GIVEN: Counter(), KIND_FAMILY: Counter()}
    for kind, name, sex, count in rows:
        count_by_key[kind][(name, sex)] += count
    registry_dir = registry_dir or REGISTRY_DIR
    registry_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, int] = {}
    for kind, counts in count_by_key.items():
        path = registry_path(region, kind, registry_dir=registry_dir)
        with path.open("w", encoding="utf-8") as handle:
            for (name, sex), count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
                handle.write(f"{name}\t{sex}\t{count}\n")
        written[kind] = len(counts)
    return written


def read_registry(region: str, kind: str, *, registry_dir: Path | None = None) -> Sequence[tuple[str, str, int]]:
    """`(name, sex, count)` rows, or an empty sequence when the register was never fetched."""
    path = registry_path(region, kind, registry_dir=registry_dir)
    if not path.exists():
        return ()
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            name, sex, count = line.rstrip("\n").split("\t")
            rows.append((name, sex, int(count)))
    return rows


def available_regions(*, registry_dir: Path | None = None) -> frozenset[str]:
    """Countries with both normalized tables on disk."""
    registry_dir = registry_dir or REGISTRY_DIR
    if not registry_dir.exists():
        return frozenset()
    return frozenset(
        path.name.split(".")[0]
        for path in registry_dir.glob(f"*.{KIND_GIVEN}.tsv")
        if registry_path(path.name.split(".")[0], KIND_FAMILY, registry_dir=registry_dir).exists()
    )
