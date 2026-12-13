"""Contact profiles taken from Privasis-Zero profiles, backfilled from the OpenPII pools.

Name, e-mail and phone are the profile's own, cleaned as the OpenPII pools are; a phone that fails cleaning or is
already taken (the source recycles numbers heavily), and every credit card, come from the OpenPII pools, and the IP
address is synthesized.
"""

import json
import os
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

import numpy as np

from ..common.labels import PRIVASIS_KEY_BY_LABEL
from .contact_profiles import (
    IP_FIELD, ProfileSet, ProfileTally, cleaned_fields, contact_profile, draw_without_replacement, synth_ipv4,
)
from .story_fill import sex_for

# Characters read per step when streaming a multi-hundred-MB JSON array of corpus rows.
STREAM_CHUNK_BYTES = 8 << 20


def _iter_json_array_objects(path: Path) -> Iterator[dict[str, object]]:
    """Yield the objects of a JSON array (whose first character is `[`) too large to parse in one piece.

    The read position is an index into the buffer; re-slicing after every object would copy the buffer per object.
    """
    decoder = json.JSONDecoder()
    buffer, position = "", 0
    with path.open(encoding="utf-8") as handle:
        handle.read(1)
        while True:
            chunk = handle.read(STREAM_CHUNK_BYTES)
            buffer, position = buffer[position:] + chunk, 0
            while True:
                while position < len(buffer) and buffer[position] in " \t\r\n,":
                    position += 1
                if position >= len(buffer) or buffer[position] == "]":
                    break
                try:
                    obj, position = decoder.raw_decode(buffer, position)
                except ValueError:
                    break  # The object is cut off at the chunk boundary; read more before retrying.
                yield obj
            if not chunk:
                return


def load_privasis_profiles(path: Path) -> dict[str, dict[str, object]]:
    """Load `record_id -> profile` from either on-disk Privasis shape, caching the expensive one.

    Accepts a `{record_id: profile}` mapping (`*_profiles.json`) or a JSON array of raw corpus rows whose
    `row["profile"]` is a JSON string wrapping `{"profile": {...}}`; arrays are streamed and cached next to the
    source as `<stem>_profiles.json`.
    """
    with path.open(encoding="utf-8") as handle:
        first = handle.read(1)
    if first == "{":
        return json.loads(path.read_text(encoding="utf-8"))
    if first != "[":
        raise ValueError(f"{path} is neither a profile mapping nor a JSON array")
    cache_path = path.with_name(f"{path.stem}_profiles.json")
    if cache_path.exists() and cache_path.stat().st_mtime_ns >= path.stat().st_mtime_ns:
        return json.loads(cache_path.read_text(encoding="utf-8"))

    profile_by_id: dict[str, dict[str, object]] = {}
    for row in _iter_json_array_objects(path):
        record_id, raw_profile = row.get("id"), row.get("profile")
        if not record_id or not isinstance(raw_profile, str):
            continue
        try:
            profile = json.loads(raw_profile).get("profile")
        except json.JSONDecodeError:
            continue
        if isinstance(profile, dict):
            profile_by_id[str(record_id)] = profile
    # Write via a temporary file so an interrupted run never leaves a truncated cache behind.
    temporary = cache_path.with_suffix(".json.partial")
    temporary.write_text(json.dumps(profile_by_id, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, cache_path)
    return profile_by_id


def privasis_profiles(
    profile_by_id: Mapping[str, Mapping[str, object]], fallback_pools: Mapping[str, Sequence[str]], total: int,
    rng: np.random.Generator, group: str, profile_language: str,
) -> tuple[list[dict[str, object]], ProfileTally]:
    """Build contact profiles from Privasis-Zero profiles, backfilling what the source lacks.

    `fallback_pools` supplies every credit card and the phone of any profile whose own number was taken;
    `profile_language` "en" forces ASCII names, anything else accepts every script.
    """
    profile_script = "Latn" if profile_language == "en" else "Any"
    # Phones are only needed for collisions, but the source recycles numbers heavily, so reserve a full queue.
    cards = draw_without_replacement(fallback_pools["CREDITCARDNUMBER"], total, rng)
    phones = iter(draw_without_replacement(fallback_pools["TELEPHONENUM"], total, rng))
    used_ips: set[str] = set()
    built = ProfileSet(unique_fields=("email", "phone_number"))

    record_ids = sorted(profile_by_id)
    for record_id in built.candidates(record_ids, total, rng):
        profile = profile_by_id[record_id]
        cleaned = cleaned_fields(profile, PRIVASIS_KEY_BY_LABEL, profile_language, profile_script)
        if cleaned["GIVENNAME"] is None or cleaned["SURNAME"] is None:
            rejection = "name_failed_cleaning"
        elif cleaned["EMAIL"] is None:
            rejection = "email_failed_cleaning"
        else:
            rejection = built.duplicate(name=f"{cleaned['GIVENNAME']} {cleaned['SURNAME']}", email=cleaned["EMAIL"])
        if rejection is not None:
            built.tally.reject(rejection)
            continue

        synthesized = [IP_FIELD, "credit_card_number"]
        phone = cleaned["TELEPHONENUM"]
        if phone is None or phone in built.used["phone_number"]:
            phone = next((value for value in phones if value not in built.used["phone_number"]), None)
            if phone is None:
                raise RuntimeError("exhausted the OpenPII phone pool while backfilling Privasis profiles")
            synthesized.append("phone_number")
        # Privasis has no language column; `native_language` is the axis the English / non-English split is cut on.
        native_language = str(profile.get("native_language", "unknown")).strip().lower() or "unknown"
        built.add(contact_profile(
            f"privasis_{record_id[:16]}", source="privasis", group=group, language=native_language,
            script=profile_script, given_name=cleaned["GIVENNAME"], last_name=cleaned["SURNAME"],
            # The source gender is the one signal coherent with the name.
            sex=sex_for({"profile_id": record_id, "sex": profile.get("sex")}), email=cleaned["EMAIL"],
            phone_number=phone, credit_card_number=cards[len(built.profiles)], ip=synth_ipv4(rng, used_ips),
            synthesized=synthesized,
        ))
    return built.require(total, f"{len(record_ids):,} candidates; supply a larger --privasis-profiles-path")
