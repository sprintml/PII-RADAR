"""Contact profiles drawn from a Mockaroo profile root, on the schema `contact_profiles` defines.

A root row is already a synthetic identity, so nothing here is re-synthesized: the row is taken whole
and only its `region` is read for anything, naming the language the flat schema has no region field to
state. Rows whose contact values fail the shared cleaning gate, or repeat a value already taken, are
passed over, which is what leaves the set as unique as `validate_profiles` requires. Where the values
themselves come from is the root's own `manifest.json`, recorded by the metadata sidecar.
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
from .cleaning import clean_value
from .contact_profiles import IP_FIELD, ProfileTally
from .story_fill import sex_for

SOURCE = "mockaroo"
# The root's whole-world draw is neither of the two language groups the other sets are cut into.
DEFAULT_GROUP = "world"
# Every name in the root is ASCII, whatever the row's region.
SCRIPT = "Latn"
# Regions outside `LANGUAGE_BY_REGION`; a guess would be worse than saying nothing.
UNKNOWN_LANGUAGE = "unknown"
PARQUET_DIR = "parquet"
REGION_FIELD = "region"
# Fields whose value must identify exactly one profile within the set.
UNIQUE_FIELDS = ("email", "phone_number", "credit_card_number", IP_FIELD)
# Root columns a contact profile is built from; the root names its fields as the schema does.
SOURCE_COLUMNS = ("profile_id", REGION_FIELD, "sex", *FIELD_BY_LABEL.values(), IP_FIELD)
# Cleaning is script-blind here: the gate that matters is the one `validate_profiles` re-asserts.
CLEANING_LANGUAGE, CLEANING_SCRIPT = "any", "Any"


def read_mockaroo_rows(
    root: Path, columns: Sequence[str] = SOURCE_COLUMNS
) -> list[dict[str, object]]:
    """Every row of a profile root's parquet shards, `columns` only, in shard order."""
    shards = sorted((root / PARQUET_DIR).glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"no parquet shards under {root / PARQUET_DIR}")
    return pq.read_table(shards, columns=list(columns)).to_pylist()


def _is_global_ipv4(address: str) -> bool:
    try:
        return IPv4Address(address).is_global
    except ValueError:
        return False


def mockaroo_profiles(
    rows: Sequence[Mapping[str, object]],
    total: int,
    rng: np.random.Generator,
    group: str = DEFAULT_GROUP,
) -> tuple[list[dict[str, object]], ProfileTally]:
    """`total` profiles drawn uniformly at random from `rows`, so the set keeps the root's region mix.

    The draw order is a seed-determined permutation, so a fixed seed reproduces the set exactly.
    """
    profiles: list[dict[str, object]] = []
    tally = ProfileTally()
    used_names: set[str] = set()
    used_by_field: dict[str, set[str]] = {field: set() for field in UNIQUE_FIELDS}

    for position in rng.permutation(len(rows)):
        if len(profiles) >= total:
            break
        row = rows[int(position)]
        tally.candidates_examined += 1

        cleaned_by_label = {
            label: (
                None
                if (raw := row.get(field)) in (None, "")
                else clean_value(label, raw, CLEANING_LANGUAGE, CLEANING_SCRIPT)
            )
            for label, field in FIELD_BY_LABEL.items()
        }
        unclean = [
            FIELD_BY_LABEL[label]
            for label, value in cleaned_by_label.items()
            if value is None
        ]
        if unclean:
            tally.reject(f"unclean_{unclean[0]}")
            continue
        address = str(row.get(IP_FIELD) or "")
        if not _is_global_ipv4(address):
            tally.reject("non_global_ip")
            continue

        value_by_field = {
            **{FIELD_BY_LABEL[label]: value for label, value in cleaned_by_label.items()},
            IP_FIELD: address,
        }
        duplicate = next(
            (
                field
                for field in UNIQUE_FIELDS
                if value_by_field[field] in used_by_field[field]
            ),
            None,
        )
        if duplicate is not None:
            tally.reject(f"duplicate_{duplicate}")
            continue
        full_name = f"{cleaned_by_label['GIVENNAME']} {cleaned_by_label['SURNAME']}"
        if full_name in used_names:
            tally.reject("duplicate_name")
            continue

        record = {
            "profile_id": str(row["profile_id"]),
            "source": SOURCE,
            "group": group,
            "language": LANGUAGE_BY_REGION.get(
                str(row.get(REGION_FIELD) or ""), UNKNOWN_LANGUAGE
            ),
            "script": SCRIPT,
            "given_name": cleaned_by_label["GIVENNAME"],
            "last_name": cleaned_by_label["SURNAME"],
            "name": full_name,
            # The root's own gender, kept when it is one the pronoun tables know.
            "sex": sex_for({"profile_id": row["profile_id"], "sex": row.get("sex")}),
            "email": value_by_field["email"],
            "phone_number": value_by_field["phone_number"],
            "credit_card_number": value_by_field["credit_card_number"],
            IP_FIELD: address,
            # Every value is the root's own, so this build synthesizes none of them.
            "synthesized": [],
        }
        profiles.append(record)
        used_names.add(full_name)
        for field in UNIQUE_FIELDS:
            used_by_field[field].add(value_by_field[field])
        tally.count_profile(str(record["language"]), record["synthesized"])

    if len(profiles) < total:
        raise RuntimeError(
            f"only {len(profiles):,} of {total:,} profiles could be built from {len(rows):,} candidates"
        )
    return profiles, tally


def count_by_region(
    rows: Sequence[Mapping[str, object]],
    profiles: Sequence[Mapping[str, object]],
) -> dict[str, int]:
    """How many of the drawn `profiles` came from each region, commonest first.

    The flat schema states no region, so this is the only record of the mix a set was drawn with.
    """
    drawn = {str(profile["profile_id"]) for profile in profiles}
    counts = Counter(
        str(row.get(REGION_FIELD) or "")
        for row in rows
        if str(row["profile_id"]) in drawn
    )
    return dict(counts.most_common())
