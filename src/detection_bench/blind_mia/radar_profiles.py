"""PII-RADAR-sampled contact profiles, on the flat contact schema of the other blind-MIA pools.

A pool is one checkpoint's `RADAR_EVAL_DIR/<experiment>` directory: the evaluator writes one Arrow
file per shard with the decoded key/value entries of every sampled profile. Only the fields the
flat pools share are read across, plus the sampled `region`, which is all a generated row says
about the locale it imitates.

Malformed samples are the rule rather than the exception (a third of a shard runs field names
together into keys such as `phone phone_numberteltel country`), so rows are filtered to the
evaluator's `schema_valid` flag by default; otherwise an attack separates the pools on generation
noise. `parse_valid` is not the flag to use: it also demands a tokenizer round trip that fails on
well-formed profiles and holds for under 5% of a shard.
"""

from __future__ import annotations

from collections.abc import Mapping

import pyarrow as pa
from pyarrow import ipc

from ..common.paths import RADAR_EVAL_DIR

SHARD_GLOB = "generated_profiles.shard-*.arrow"
# A generated pool is addressed as `radar:<experiment>` wherever a source label is expected.
SOURCE_PREFIX = "radar:"

DISPLAY_NAME = "PII-RADAR"


CONTACT_KEYS = (
    "given_name",
    "last_name",
    "email",
    "phone_number",
    "credit_card_number",
    "ip_address",
)
SAMPLED_KEYS = ("region", "sex", *CONTACT_KEYS)

ENGLISH_REGIONS = frozenset({"AU", "CA", "GB", "IE", "NZ", "UK", "US"})


def source_name(experiment: str) -> str:
    return f"{SOURCE_PREFIX}{experiment}"


def is_radar_source(source: str) -> bool:
    return source.startswith(SOURCE_PREFIX)


def display_source(source: str) -> str:
    return DISPLAY_NAME if is_radar_source(source) else source


def read_pool(experiment: str) -> pa.Table:
    paths = sorted((RADAR_EVAL_DIR / experiment).glob(SHARD_GLOB))
    if not paths:
        raise FileNotFoundError(
            f"no {SHARD_GLOB} shards under {RADAR_EVAL_DIR / experiment}"
        )
    # The evaluator writes the IPC *file* format, which `open_stream` cannot read.
    return pa.concat_tables(ipc.open_file(str(path)).read_all() for path in paths)


def group_for_region(region: str | None) -> str:
    """The language group a sampled region stands in for."""
    return (
        "english"
        if (region or "").strip().upper() in ENGLISH_REGIONS
        else "non_english"
    )


def profile_row(record: Mapping[str, object], source: str) -> dict[str, object]:
    """One sampled profile on the contact schema the flat and nested pools share."""
    # A repeated key keeps its first value, the tie-break the evaluator's own metrics use.
    value_by_key: dict[str, str] = {}
    for key, value in zip(record["keys"], record["values"]):
        value_by_key.setdefault(key, value)
    sampled = {
        key: str(value_by_key.get(key) or "").strip() or None for key in SAMPLED_KEYS
    }
    group = group_for_region(sampled["region"])
    evaluation_index = int(record["evaluation_index"])
    return {
        "profile_id": f"{source}_{evaluation_index:06d}",
        "source": source,
        # The sampler's running index, kept so a pool can be cut into generation-order slices.
        "evaluation_index": evaluation_index,
        "group": group,
        # As in the nested pools, the English group is `en` and everything else names its own locale.
        "language": "en" if group == "english" else (sampled["region"] or "unknown"),
        "script": "Latn",
        "name": " ".join(
            part for part in (sampled["given_name"], sampled["last_name"]) if part
        )
        or None,
        **sampled,
        "sex": (sampled["sex"] or "").lower(),
        # Every value is model output, so no field here is more sourced than another.
        "synthesized": sorted(CONTACT_KEYS),
    }


def generated_rows(
    experiment: str, *, schema_valid_only: bool = True
) -> list[dict[str, object]]:
    """An experiment's sampled profiles on the contact schema, well-formed ones only by default."""
    source = source_name(experiment)
    return [
        profile_row(record, source)
        for record in read_pool(experiment).to_pylist()
        if record["schema_valid"] or not schema_valid_only
    ]
