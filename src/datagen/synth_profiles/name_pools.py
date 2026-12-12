"""Per-country name pools: which source supplies them, how each is cleaned, and how each is weighted.

Three sources, in order of trust. An official register carries bearer counts, which become the
draw weights. A curated locale list (Faker) is clean but small and mostly unweighted. The
`names-dataset` fallback is neither: it is derived from a social-network dump, so only the head of
its per-country ranking is kept and it is drawn Zipf-weighted. Every source passes the same
hygiene filter, because none of them is free of business names, joint accounts or wrong-script rows.
"""

from __future__ import annotations

import importlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from ..common.text import ascii_name_token
from ..pii_quality.email_patterns import NAME_PARTICLES
from . import name_registries, tables
from .constants import (
    MAX_FALLBACK_FAMILY_RANK,
    MAX_FALLBACK_GIVEN_RANK,
    MIN_NAME_POOL,
    MIN_REGISTRY_FAMILY_COUNT,
    MIN_REGISTRY_GIVEN_COUNT,
    PROVENANCE_NAME_CURATED,
    PROVENANCE_NAME_REGISTRY,
    PROVENANCE_NAMES,
)
from .identity import script_for_name

SEX_FEMALE = name_registries.SEX_FEMALE
SEX_MALE = name_registries.SEX_MALE
SEX_ANY = name_registries.SEX_ANY

SOURCE_REGISTRY = "registry"
SOURCE_FAKER = "faker"
SOURCE_NAMES_DATASET = "names_dataset"
SOURCE_SEPARATOR = "+"

MIN_NAME_LENGTH = 2
MAX_NAME_LENGTH = 24
# The two marks a name may carry between letters. A given name is one token; a family name may be
# double-barrelled or carry a particle (`van der Berg`), so it may hold spaces between whole tokens.
INNER_MARKS = frozenset("-'")
MAX_REPEATED_LETTER = 2
# A family name is at most a double barrel with a particle between (`Ferreira Da Silva`, `van der Berg`); every
# token is capitalized or a known particle, and the last one is never a particle (`Dussen van` is a list error).
MAX_FAMILY_TOKENS = 3

# Faker's base provider is `("Doe",)`; a locale that keeps it stores its surnames under another name.
FAKER_PLACEHOLDER_SURNAMES = frozenset({"Doe"})


@dataclass(frozen=True)
class NameRow:
    name: str
    sex: str
    weight: float


@dataclass(frozen=True)
class NamePoolRows:
    """One country's pools plus the provenance label each was drawn under."""

    given: tuple[NameRow, ...]
    family: tuple[NameRow, ...]
    given_source: str
    family_source: str
    # Whether the script rule had to be dropped to reach `MIN_NAME_POOL` (names-dataset romanizes CJK/Korean names).
    script_relaxed: bool = False


def _letters_ok(name: str, *, allow_space: bool) -> bool:
    if not name or name[0] in INNER_MARKS or name[-1] in INNER_MARKS or name[0] == " " or name[-1] == " ":
        return False
    previous = ""
    for char in name:
        if char.isalpha():
            pass
        elif char in INNER_MARKS or (char == " " and allow_space):
            if not previous.isalpha():
                return False
        else:
            return False
        previous = char
    return True


def _family_tokens_ok(tokens: Sequence[str]) -> bool:
    if len(tokens) > MAX_FAMILY_TOKENS or any(len(token) < MIN_NAME_LENGTH for token in tokens):
        return False
    if not tokens[-1][0].isupper():
        return False
    return all(token[0].isupper() or token.casefold() in NAME_PARTICLES for token in tokens)


def _has_letter_run(name: str, longer_than: int) -> bool:
    run, previous = 0, ""
    for char in name.casefold():
        run = run + 1 if char == previous else 1
        if run > longer_than:
            return True
        previous = char
    return False


def is_clean_name(name: str, *, kind: str, script: str | None) -> bool:
    """The hygiene rule every source passes: letters and inner marks only, one token for a given name,
    sane length, no stutter (`Paulinkaa` is two letters and passes; `Aaagnieszka` is not), the language's script."""
    allow_space = kind == name_registries.KIND_FAMILY
    if not MIN_NAME_LENGTH <= len(name) <= MAX_NAME_LENGTH:
        return False
    if not _letters_ok(name, allow_space=allow_space):
        return False
    if allow_space and not _family_tokens_ok(name.split()):
        return False
    if _has_letter_run(name, MAX_REPEATED_LETTER):
        return False
    return script is None or script_for_name(name) == script


def clean_rows(rows: Iterable[NameRow], *, kind: str, script: str | None) -> tuple[NameRow, ...]:
    """Filter, then merge duplicates on the name keeping the heavier row, sorted heaviest first."""
    best_by_name: dict[str, NameRow] = {}
    for row in rows:
        if row.weight <= 0 or not is_clean_name(row.name, kind=kind, script=script):
            continue
        current = best_by_name.get(row.name)
        if current is None or row.weight > current.weight:
            best_by_name[row.name] = row
    return tuple(sorted(best_by_name.values(), key=lambda row: (-row.weight, row.name)))


def registry_rows(region: str, kind: str) -> tuple[NameRow, ...]:
    floor = MIN_REGISTRY_GIVEN_COUNT if kind == name_registries.KIND_GIVEN else MIN_REGISTRY_FAMILY_COUNT
    return tuple(
        NameRow(name, sex, float(count))
        for name, sex, count in name_registries.read_registry(region, kind)
        if count >= floor
    )


def _faker_list(provider: object, attribute: str) -> Sequence[tuple[str, float]]:
    values = getattr(provider, attribute, None)
    if values is None or callable(values):
        return ()
    if isinstance(values, Mapping):
        return tuple((str(name), float(weight)) for name, weight in values.items())
    return tuple((str(name), 1.0) for name in values)


def faker_rows(locale: str, kind: str) -> tuple[NameRow, ...]:
    """A Faker locale's curated lists; weights are Faker's own where it ships them (`OrderedDict`), else uniform."""
    provider = importlib.import_module(f"faker.providers.person.{locale}").Provider
    if kind == name_registries.KIND_GIVEN:
        return tuple(
            NameRow(name, sex, weight)
            for attribute, sex in (("first_names_female", SEX_FEMALE), ("first_names_male", SEX_MALE))
            for name, weight in _faker_list(provider, attribute)
        )
    surnames = _faker_list(provider, "last_names")
    if {name for name, _ in surnames} <= FAKER_PLACEHOLDER_SURNAMES:
        surnames = _faker_list(provider, "unisex_last_names")
    return tuple(NameRow(name, SEX_ANY, weight) for name, weight in surnames)


def weighted_by_registry(rows: Sequence[NameRow], region: str, kind: str) -> tuple[tuple[NameRow, ...], bool]:
    """Re-weight curated rows by a register that lists the same names without diacritics (IBGE writes `Jose`).

    The curated spelling is kept and the register's count becomes its weight, matched on the ASCII fold;
    a curated name the register does not list keeps the register's smallest count. Returns the rows
    unchanged, flagged False, when the region has no register rows of that kind.
    """
    registry = name_registries.read_registry(region, kind)
    if not registry:
        return tuple(rows), False
    count_by_fold: dict[tuple[str, str], float] = {}
    for name, sex, count in registry:
        key = (ascii_name_token(name), sex)
        count_by_fold[key] = max(count_by_fold.get(key, 0.0), float(count))
    floor = min(count_by_fold.values())
    reweighted = tuple(
        NameRow(row.name, row.sex, count_by_fold.get((ascii_name_token(row.name), row.sex), floor)) for row in rows
    )
    return reweighted, True


def names_dataset_rows(dataset: object, region: str, kind: str) -> tuple[NameRow, ...]:
    """The head of names-dataset's per-country ranking, Zipf-weighted (`1 / rank`)."""
    if kind == name_registries.KIND_GIVEN:
        records, cap = dataset.first_names, MAX_FALLBACK_GIVEN_RANK  # type: ignore[attr-defined]
    else:
        records, cap = dataset.last_names, MAX_FALLBACK_FAMILY_RANK  # type: ignore[attr-defined]
    rows = []
    for name, record in records.items():
        rank = record.get("rank", {}).get(region)
        if not rank or rank > cap:
            continue
        if kind == name_registries.KIND_GIVEN:
            gender = record.get("gender") or {}
            sex = SEX_FEMALE if gender.get("F", 0) >= gender.get("M", 0) else SEX_MALE
        else:
            sex = SEX_ANY
        rows.append(NameRow(name, sex, 1.0 / rank))
    return tuple(rows)


def _component_rows(component: str, region: str, kind: str, *, dataset: object) -> tuple[tuple[NameRow, ...], str]:
    """Rows and provenance label for one `kind:argument` component of a source spec."""
    source, _, argument = component.partition(":")
    if source == SOURCE_REGISTRY:
        return registry_rows(region, kind), f"{PROVENANCE_NAME_REGISTRY}:{argument}"
    if source == SOURCE_FAKER:
        rows, weighted = weighted_by_registry(faker_rows(argument, kind), region, kind)
        label = f"{PROVENANCE_NAME_CURATED}:faker_{argument}"
        if weighted:
            label = f"{label}_weighted_by_{name_registries.SPEC_BY_REGION[region].label}"
        return rows, label
    if source == SOURCE_NAMES_DATASET:
        cap = MAX_FALLBACK_GIVEN_RANK if kind == name_registries.KIND_GIVEN else MAX_FALLBACK_FAMILY_RANK
        pool_region = argument or region
        donor = "" if pool_region == region else f"donor_{pool_region}_"
        return names_dataset_rows(dataset, pool_region, kind), f"{PROVENANCE_NAMES}:{donor}rank<={cap}"
    raise ValueError(f"unknown name source {component!r}")


def source_spec_for(region: str, *, covered_by_names_dataset: frozenset[str]) -> str:
    """The `+`-joined component list for a region: its curated entry, else names-dataset natively or via a donor."""
    spec = tables.NAME_SOURCE_BY_REGION.get(region)
    if spec is not None:
        return spec
    pool_region = region if region in covered_by_names_dataset else tables.NAME_POOL_REGION_BY_REGION.get(region, "US")
    if pool_region not in covered_by_names_dataset:
        pool_region = "US"
    return f"{SOURCE_NAMES_DATASET}:{pool_region}"


def build_pool(region: str, spec: str, *, dataset: object, min_rows: int = MIN_NAME_POOL) -> NamePoolRows:
    """Resolve a spec such as `faker:pt_BR` or `names_dataset:GB`: each pool comes from the first component
    that still holds `min_rows` rows after cleaning; the script rule is relaxed before a component is given up."""
    script = tables.SCRIPT_BY_LANGUAGE.get(tables.LANGUAGE_BY_REGION.get(region, ""))
    chosen: dict[str, tuple[tuple[NameRow, ...], str]] = {}
    relaxed = False
    for kind in (name_registries.KIND_GIVEN, name_registries.KIND_FAMILY):
        chosen[kind] = ((), "")
        for component in spec.split(SOURCE_SEPARATOR):
            rows, label = _component_rows(component, region, kind, dataset=dataset)
            cleaned = clean_rows(rows, kind=kind, script=script)
            if len(cleaned) < min_rows and script is not None:
                cleaned = clean_rows(rows, kind=kind, script=None)
                relaxed = relaxed or len(cleaned) >= min_rows
            if len(cleaned) >= min_rows:
                chosen[kind] = (cleaned, label)
                break
    given, given_source = chosen[name_registries.KIND_GIVEN]
    family, family_source = chosen[name_registries.KIND_FAMILY]
    return NamePoolRows(
        given=given, family=family, given_source=given_source, family_source=family_source, script_relaxed=relaxed
    )
