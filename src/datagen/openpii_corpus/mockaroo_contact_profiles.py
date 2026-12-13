"""Contact profiles drawn from a Mockaroo profile root, on the schema `contact_profiles` defines.

A root row is already a synthetic identity, so nothing is re-synthesized: the row is taken whole and only its `region`
is read, naming the language the flat schema has no region field to state. Rows whose contact values fail the shared
cleaning gate, or repeat a value already taken, are passed over, which leaves the set as unique as
`validate_profiles` requires. Where the values come from is the root's own `manifest.json`.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from ipaddress import IPv4Address
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from ..common.labels import CONTACT_FIELD_BY_LABEL as FIELD_BY_LABEL
from ..synth_profiles.tables import LANGUAGE_BY_REGION
from .contact_profiles import IP_FIELD, ProfileSet, ProfileTally, cleaned_fields, contact_profile
from .story_fill import sex_for

SOURCE = "mockaroo"
# The root's whole-world draw is neither of the two language groups the other sets are cut into.
DEFAULT_GROUP = "world"
# Every name in the root is ASCII, whatever the row's region.
SCRIPT = "Latn"
# For regions outside `LANGUAGE_BY_REGION`; a guess would be worse than saying nothing.
UNKNOWN_LANGUAGE = "unknown"
# Fields whose value must identify exactly one profile within the set.
UNIQUE_FIELDS = ("email", "phone_number", "credit_card_number", IP_FIELD)
# Root columns a contact profile is built from; the root names its fields as the schema does.
SOURCE_COLUMNS = ("profile_id", "region", "sex", *FIELD_BY_LABEL.values(), IP_FIELD)


def read_mockaroo_rows(root: Path, columns: Sequence[str] = SOURCE_COLUMNS) -> list[dict[str, object]]:
    """Every row of a profile root's parquet shards, `columns` only, in shard order."""
    shards = sorted((root / "parquet").glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"no parquet shards under {root / 'parquet'}")
    return pq.read_table(shards, columns=list(columns)).to_pylist()


def mockaroo_profiles(
    rows: Sequence[Mapping[str, object]], total: int, rng: np.random.Generator, group: str = DEFAULT_GROUP
) -> tuple[list[dict[str, object]], ProfileTally]:
    """`total` profiles drawn uniformly (a seed-determined permutation) from `rows`, keeping the root's region mix."""
    built = ProfileSet(unique_fields=UNIQUE_FIELDS)
    for row in built.candidates(rows, total, rng):
        # Cleaning is script-blind here: the gate that matters is the one `validate_profiles` re-asserts.
        cleaned = cleaned_fields(row, FIELD_BY_LABEL, "any", "Any")
        if unclean := [FIELD_BY_LABEL[label] for label, value in cleaned.items() if value is None]:
            built.tally.reject(f"unclean_{unclean[0]}")
            continue
        address = str(row.get(IP_FIELD) or "")
        try:
            is_global = IPv4Address(address).is_global
        except ValueError:
            is_global = False
        if not is_global:
            built.tally.reject("non_global_ip")
            continue
        value_by_field = {**{FIELD_BY_LABEL[label]: value for label, value in cleaned.items()}, IP_FIELD: address}
        name = f"{cleaned['GIVENNAME']} {cleaned['SURNAME']}"
        if rejection := built.duplicate(**{field: value_by_field[field] for field in UNIQUE_FIELDS}, name=name):
            built.tally.reject(rejection)
            continue
        built.add(contact_profile(
            str(row["profile_id"]), source=SOURCE, group=group,
            language=LANGUAGE_BY_REGION.get(str(row.get("region") or ""), UNKNOWN_LANGUAGE), script=SCRIPT,
            given_name=cleaned["GIVENNAME"], last_name=cleaned["SURNAME"],
            # The root's own gender, kept when it is one the pronoun tables know.
            sex=sex_for({"profile_id": row["profile_id"], "sex": row.get("sex")}),
            email=value_by_field["email"], phone_number=value_by_field["phone_number"],
            credit_card_number=value_by_field["credit_card_number"], ip=address,
            # Every value is the root's own, so this build synthesizes none of them.
            synthesized=[],
        ))
    return built.require(total, f"{len(rows):,} candidates")


def count_by_region(rows: Sequence[Mapping[str, object]], profiles: Sequence[Mapping[str, object]]) -> dict[str, int]:
    """How many drawn `profiles` came from each region, commonest first; the flat schema states no region."""
    drawn = {str(profile["profile_id"]) for profile in profiles}
    return dict(Counter(str(row.get("region") or "") for row in rows if str(row["profile_id"]) in drawn).most_common())
