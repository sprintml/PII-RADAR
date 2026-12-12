"""One phone per Mockaroo profile: the preferred column when it is a real line, else any real line, else a new one.

Mockaroo drew its eight phone columns and `preferred_phone_type` independently, so after the export
nulled the grader's rejects a row holds a ragged mix and the preference points at a null column in
most rows. The chooser applies the same three conditions the synth generator guarantees (valid,
attributed to the row's own region, mobile or fixed line) to what survived, and rows with nothing
left get a number decoded from the verified prefix tables under a Mockaroo-specific key, so the
synth set's numbers are never reissued. Uniqueness is settled in one ordered pass over the whole
set: a kept number already taken by an earlier row or by another set is regenerated, never nulled.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, MutableMapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from types import MappingProxyType

from .constants import PROVENANCE_ABSENT, PROVENANCE_PHONENUMBERS
from .phones import canonical_line_number, capacity, format_variants, phone_for
from .rng import variant_choice

PHONE_FIELD = "phone_number"
PHONE_CANONICAL_FIELD = "phone_number_canonical"
PREFERRED_TYPE_FIELD = "preferred_phone_type"
PHONE_EXTENSION_FIELD = "phone_extension"

# Fallback order when the preferred column is null or not a line; `phone_number` first because it
# is Mockaroo's generic column and the one the export kept most often.
PHONE_COLUMNS = (
    "phone_number",
    "mobile_phone",
    "home_phone",
    "work_phone",
    "other_phone",
    "intl_phone",
    "voip_phone",
    "fax_number",
)
PHONE_COLUMN_BY_PREFERRED_TYPE: Mapping[str, str] = MappingProxyType(
    {
        "mobile": "mobile_phone",
        "home": "home_phone",
        "work": "work_phone",
        "fax": "fax_number",
        "voip": "voip_phone",
        "other": "other_phone",
    }
)
# Removed from the shards once the single phone is chosen; `phone_number` itself is replaced.
DROPPED_PHONE_COLUMNS = (
    *(column for column in PHONE_COLUMNS if column != PHONE_FIELD),
    PREFERRED_TYPE_FIELD,
    PHONE_EXTENSION_FIELD,
)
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
TALLY_REGENERATED_DUPLICATE = "regenerated:duplicate_in_set"
TALLY_REGENERATED_TAKEN = "regenerated:taken_by_other_set"
TALLY_REJECTED = "rejected"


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


def is_kept(provenance: str) -> bool:
    """Whether the phone is one of Mockaroo's own values rather than a regenerated or absent one."""
    return provenance.startswith((PROVENANCE_PREFERRED, PROVENANCE_FALLBACK))


def choose_phone(row: Mapping[str, object], *, region: str, reissue_regenerated: bool = False) -> PhoneChoice:
    """The preferred column if it holds a line of `region`, else the first such column in `PHONE_COLUMNS`.

    On a root an earlier run already consolidated the choice is kept so a rerun changes nothing.
    `reissue_regenerated` makes the regenerated and absent rows pending again (the kept Mockaroo
    values stay), which is how a table rebuilt after a defect is applied without restoring a backup.
    """
    existing = existing_provenance(row).get(PHONE_FIELD)
    if existing is not None and existing != PROVENANCE_PENDING:
        if reissue_regenerated and not is_kept(existing):
            return PhoneChoice(value=None, canonical=None, provenance=PROVENANCE_PENDING)
        return PhoneChoice(
            value=as_text(row.get(PHONE_FIELD)) or None,
            canonical=as_text(row.get(PHONE_CANONICAL_FIELD)) or None,
            provenance=existing,
        )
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
        return PhoneChoice(value=text, canonical=canonical, provenance=f"{source}:{column}", rejected=tuple(rejected))
    return PhoneChoice(value=None, canonical=None, provenance=PROVENANCE_PENDING, rejected=tuple(rejected))


def apply_choice(values: MutableMapping[str, str | None], provenance: MutableMapping[str, str], choice: PhoneChoice) -> None:
    values[PHONE_FIELD] = choice.value
    values[PHONE_CANONICAL_FIELD] = choice.canonical
    provenance[PHONE_FIELD] = choice.provenance


def render_regenerated(e164: str, *, region: str, profile_id: str, seed: object) -> str:
    """One spelling of a regenerated number, hashed from the profile id like the synth set's renderer."""
    variants = tuple(format_variants(e164, region))
    return variants[variant_choice(profile_id, PHONE_FIELD, len(variants), salt=seed)]


def is_regenerated(provenance: Mapping[str, str]) -> bool:
    return provenance.get(PHONE_FIELD, "").startswith(f"{PROVENANCE_PHONENUMBERS}:")


def render_chunk(items: Sequence[tuple[str, str, str]], *, seed: object) -> list[str]:
    """Spellings for `(e164, region, profile_id)` triples; a worker-sized slice of the regenerated rows.

    Rendering is a pure function of the canonical number and the profile id, so a rerun that renders
    an already-rendered row again lands on the same spelling.
    """
    return [render_regenerated(e164, region=region, profile_id=profile_id, seed=seed) for e164, region, profile_id in items]


def assign_regenerated(
    rows: Sequence[tuple[MutableMapping[str, str | None], MutableMapping[str, str]]],
    *,
    regions: Sequence[str],
    profile_ids: Sequence[str],
    prefixes_by_region: Mapping[str, Sequence[str]],
    taken: AbstractSet[str] = frozenset(),
    seed: int = 0,
    render: bool = True,
) -> Counter[str]:
    """Give every row without a kept line a fresh number of its region, in place, and settle uniqueness.

    Kept numbers are claimed in row order; a later row holding a number an earlier row (or `taken`,
    the other sets' numbers in E.164) already holds is regenerated. Regenerated numbers walk a
    per-region cursor through `phone_for`, skipping anything claimed, so the result depends only on
    row order, the tables and the seed. With `render=False` the value is left in E.164 for a
    parallel `render_chunk` pass, which is where the time goes at scale.
    """
    if not len(rows) == len(regions) == len(profile_ids):
        raise ValueError("rows, regions and profile_ids must align")
    tally: Counter[str] = Counter()
    claimed: set[str] = set()
    pending: list[tuple[int, str]] = []
    for index, (values, provenance) in enumerate(rows):
        canonical = values.get(PHONE_CANONICAL_FIELD)
        if provenance.get(PHONE_FIELD) == PROVENANCE_PENDING or not canonical:
            pending.append((index, TALLY_REGENERATED))
        elif canonical in taken:
            pending.append((index, TALLY_REGENERATED_TAKEN))
        elif canonical in claimed:
            pending.append((index, TALLY_REGENERATED_DUPLICATE))
        else:
            claimed.add(canonical)

    cursor_by_region: Counter[str] = Counter()
    for index, reason in pending:
        region = regions[index]
        values, provenance = rows[index]
        prefixes = prefixes_by_region.get(region, ())
        if not prefixes:
            apply_choice(values, provenance, PhoneChoice(None, None, ABSENT_NO_PREFIXES))
            tally[ABSENT_NO_PREFIXES] += 1
            continue
        space = capacity(prefixes)
        e164 = None
        while cursor_by_region[region] < space:
            candidate = phone_for(region, cursor_by_region[region], prefixes, seed=seed, key_parts=PHONE_KEY_SALT)
            cursor_by_region[region] += 1
            if candidate not in taken and candidate not in claimed:
                e164 = candidate
                break
        if e164 is None:
            apply_choice(values, provenance, PhoneChoice(None, None, ABSENT_CAPACITY))
            tally[ABSENT_CAPACITY] += 1
            continue
        claimed.add(e164)
        rendered = render_regenerated(e164, region=region, profile_id=profile_ids[index], seed=seed) if render else e164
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
