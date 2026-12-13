"""One phone per Mockaroo profile: the preferred column when it is a real line, else any real line, else a new one.

Mockaroo drew its eight phone columns and `preferred_phone_type` independently, so after the export
nulled the grader's rejects a row holds a ragged mix and the preference points at a null column in
most rows. The chooser applies the same three conditions the synth generator guarantees (valid,
attributed to the row's own region, mobile or fixed line) to what survived, and rows with nothing
left get a number decoded from the verified prefix tables under a Mockaroo-specific key, so the
synth set's numbers are never reissued. Uniqueness is settled in one ordered pass over the whole
set: a kept number already taken by an earlier row or by another set is regenerated, never nulled.
The ordered pass is shared with `mockaroo_ips`.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from types import MappingProxyType

from .constants import PROVENANCE_ABSENT, PROVENANCE_PHONENUMBERS
from .phones import canonical_line_number, capacity, format_variants, phone_for
from .rng import variant_choice

PHONE_FIELD = "phone_number"
PHONE_CANONICAL_FIELD = "phone_number_canonical"
PREFERRED_TYPE_FIELD = "preferred_phone_type"
# Fallback order when the preferred column is null or not a line; `phone_number` first because it
# is Mockaroo's generic column and the one the export kept most often.
PHONE_COLUMNS = (
    "phone_number", "mobile_phone", "home_phone", "work_phone", "other_phone", "intl_phone", "voip_phone", "fax_number"
)
PHONE_COLUMN_BY_PREFERRED_TYPE: Mapping[str, str] = MappingProxyType(
    {"mobile": "mobile_phone", "home": "home_phone", "work": "work_phone", "fax": "fax_number", "voip": "voip_phone",
     "other": "other_phone"}
)  # fmt: skip
# Removed from the shards once the single phone is chosen; `phone_number` itself is replaced.
DROPPED_PHONE_COLUMNS = (*PHONE_COLUMNS[1:], PREFERRED_TYPE_FIELD, "phone_extension")
# Columns the chooser reads; only those present in a shard are loaded, so a rerun on a consolidated
# root (which has none of the extra columns) passes the existing choice through.
PHONE_INPUT_FIELDS = (*PHONE_COLUMNS, PREFERRED_TYPE_FIELD, PHONE_CANONICAL_FIELD)

PROVENANCE_PREFERRED = "mockaroo:preferred"
PROVENANCE_FALLBACK = "mockaroo:fallback"
# Worker-side marker; the ordered pass in the main process replaces it.
PROVENANCE_PENDING = "pending:regeneration"
ABSENT_NO_PREFIXES = f"{PROVENANCE_ABSENT}:no_phone_prefixes"
ABSENT_CAPACITY = f"{PROVENANCE_ABSENT}:phone_capacity_exhausted"
# Salts the Feistel key of `phone_for`, whose unsalted key issued the synth set's numbers.
PHONE_KEY_SALT = ("mockaroo",)
TALLY_REGENERATED = "regenerated"
TALLY_REJECTED = "rejected"

Enriched = tuple[MutableMapping[str, str | None], MutableMapping[str, str]]


@dataclass(frozen=True)
class PhoneChoice:
    """What the chooser found in one row: the phone to keep (or None), its E.164 form, and how it was chosen."""

    value: str | None
    canonical: str | None
    provenance: str
    # Columns whose surviving value failed the strict check, for the manifest tally.
    rejected: tuple[str, ...] = ()


def as_text(value: object) -> str:
    return str(value).strip() if value is not None else ""


def existing_provenance(row: Mapping[str, object]) -> dict[str, str]:
    """The row's `provenance` map, whether it arrived as a dict (jsonl) or as key/value pairs (parquet map)."""
    raw = row.get("provenance")
    if isinstance(raw, Mapping):
        return {str(k): str(v) for k, v in raw.items()}
    if isinstance(raw, Sequence) and not isinstance(raw, str):
        return {str(k): str(v) for k, v in raw}
    return {}


def choose_phone(row: Mapping[str, object], *, region: str, reissue_regenerated: bool = False) -> PhoneChoice:
    """The preferred column if it holds a line of `region`, else the first such column in `PHONE_COLUMNS`.

    On a root an earlier run already consolidated the choice is kept so a rerun changes nothing.
    `reissue_regenerated` makes the regenerated and absent rows pending again (the kept Mockaroo
    values stay), which is how a table rebuilt after a defect is applied without restoring a backup.
    """
    existing = existing_provenance(row).get(PHONE_FIELD)
    if existing is not None and existing != PROVENANCE_PENDING:
        if reissue_regenerated and not existing.startswith((PROVENANCE_PREFERRED, PROVENANCE_FALLBACK)):
            return PhoneChoice(None, None, PROVENANCE_PENDING)
        value, canonical = as_text(row.get(PHONE_FIELD)), as_text(row.get(PHONE_CANONICAL_FIELD))
        return PhoneChoice(value or None, canonical or None, existing)
    preferred = PHONE_COLUMN_BY_PREFERRED_TYPE.get(as_text(row.get(PREFERRED_TYPE_FIELD)).lower())
    order = (preferred, *(column for column in PHONE_COLUMNS if column != preferred)) if preferred else PHONE_COLUMNS
    rejected: list[str] = []
    for column in order:
        text = as_text(row.get(column))
        if not text:
            continue
        canonical = canonical_line_number(text, region)
        if canonical is None:
            rejected.append(column)
            continue
        source = PROVENANCE_PREFERRED if column == preferred else PROVENANCE_FALLBACK
        return PhoneChoice(text, canonical, f"{source}:{column}", tuple(rejected))
    return PhoneChoice(None, None, PROVENANCE_PENDING, tuple(rejected))


def apply_choice(
    values: MutableMapping[str, str | None], provenance: MutableMapping[str, str], choice: PhoneChoice
) -> None:
    values[PHONE_FIELD] = choice.value
    values[PHONE_CANONICAL_FIELD] = choice.canonical
    provenance[PHONE_FIELD] = choice.provenance


def is_regenerated(provenance: Mapping[str, str]) -> bool:
    return provenance.get(PHONE_FIELD, "").startswith(f"{PROVENANCE_PHONENUMBERS}:")


def render_chunk(items: Sequence[tuple[str, str, str]], *, seed: object) -> list[str]:
    """One spelling per `(e164, region, profile_id)`, hashed from the profile id like the synth set's renderer.

    Rendering is a pure function of the canonical number and the profile id, so a rerun that renders
    an already-rendered row again lands on the same spelling.
    """
    spellings = []
    for e164, region, profile_id in items:
        variants = tuple(format_variants(e164, region))
        spellings.append(variants[variant_choice(profile_id, PHONE_FIELD, len(variants), salt=seed)])
    return spellings


def claim_kept(
    rows: Sequence[Enriched], *, field: str, value_field: str, taken: AbstractSet[str]
) -> tuple[set[str], list[tuple[int, str]]]:
    """Claim the kept values in row order; returns them and the `(row, tally reason)` of every row to regenerate.

    A row is regenerated when it is pending or empty, or holds a value `taken` (the other sets') or an
    earlier row already holds.
    """
    claimed: set[str] = set()
    pending: list[tuple[int, str]] = []
    for index, (values, provenance) in enumerate(rows):
        value = values.get(value_field)
        if provenance.get(field) == PROVENANCE_PENDING or not value:
            pending.append((index, TALLY_REGENERATED))
        elif value in taken:
            pending.append((index, f"{TALLY_REGENERATED}:taken_by_other_set"))
        elif value in claimed:
            pending.append((index, f"{TALLY_REGENERATED}:duplicate_in_set"))
        else:
            claimed.add(value)
    return claimed, pending


def next_free(
    cursors: Counter, key: str, space: int, candidate_at: Callable[[int], str], unavailable: Sequence[AbstractSet[str]]
) -> str | None:
    """Walk `key`'s cursor through `candidate_at` to the first value in none of `unavailable`, or None past `space`."""
    while cursors[key] < space:
        candidate = candidate_at(cursors[key])
        cursors[key] += 1
        if not any(candidate in values for values in unavailable):
            return candidate
    return None


def assign_regenerated(
    rows: Sequence[Enriched], *, regions: Sequence[str], profile_ids: Sequence[str],
    prefixes_by_region: Mapping[str, Sequence[str]], taken: AbstractSet[str] = frozenset(), seed: int = 0,
    render: bool = True,
) -> Counter[str]:  # fmt: skip
    """Give every row without a kept line a fresh number of its region, in place, and settle uniqueness.

    Regenerated numbers walk a per-region cursor through `phone_for`, skipping anything claimed, so the result
    depends only on row order, the tables and the seed. With `render=False` the value is left in E.164 for a
    parallel `render_chunk` pass, which is where the time goes at scale.
    """
    if not len(rows) == len(regions) == len(profile_ids):
        raise ValueError("rows, regions and profile_ids must align")
    tally: Counter[str] = Counter()
    claimed, pending = claim_kept(rows, field=PHONE_FIELD, value_field=PHONE_CANONICAL_FIELD, taken=taken)
    cursors: Counter[str] = Counter()
    for index, reason in pending:
        region = regions[index]
        values, provenance = rows[index]
        prefixes = prefixes_by_region.get(region, ())
        e164 = None
        if prefixes:

            def number_at(i: int) -> str:
                return phone_for(region, i, prefixes, seed=seed, key_parts=PHONE_KEY_SALT)  # noqa: B023

            e164 = next_free(cursors, region, capacity(prefixes), number_at, (taken, claimed))
        if e164 is None:
            absent = ABSENT_CAPACITY if prefixes else ABSENT_NO_PREFIXES
            apply_choice(values, provenance, PhoneChoice(None, None, absent))
            tally[absent] += 1
            continue
        claimed.add(e164)
        rendered = render_chunk([(e164, region, profile_ids[index])], seed=seed)[0] if render else e164
        apply_choice(values, provenance, PhoneChoice(rendered, e164, f"{PROVENANCE_PHONENUMBERS}:{region}"))
        tally[reason] += 1
    return tally


def rejection_tally(choices: Sequence[PhoneChoice]) -> Counter[str]:
    """How often each column's surviving value failed the strict check."""
    return Counter(f"{TALLY_REJECTED}:{column}" for choice in choices for column in choice.rejected)


def phone_rules() -> dict[str, object]:
    return {
        "phone_columns_in_fallback_order": list(PHONE_COLUMNS),
        "phone_column_by_preferred_type": dict(PHONE_COLUMN_BY_PREFERRED_TYPE),
        "dropped_columns": list(DROPPED_PHONE_COLUMNS),
        "line_check": "phonenumbers: valid, region_code_for_number == region, type in mobile/fixed_line",
        "regenerated_key_salt": list(PHONE_KEY_SALT),
    }
