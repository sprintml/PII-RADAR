"""Contact profiles taken from Privasis-Zero profiles, backfilled from the OpenPII pools.

Name, e-mail and phone are the profile's own, cleaned as the OpenPII pools are; a phone that fails cleaning or is
already taken (the source recycles numbers heavily), and every credit card, come from the OpenPII pools
(`openpii_contact_profiles.pooled_fallback`), and the IP address is synthesized.
"""

import json
import os
from collections.abc import Collection, Iterator, Mapping, Sequence
from pathlib import Path

import numpy as np

from ..common.labels import PRIVASIS_KEY_BY_LABEL
from .cleaning import clean_value
from .contact_profiles import IP_FIELD, ProfileSet, ProfileTally, contact_profile, draw_without_replacement, synth_ipv4
from .story_fill import sex_for

# Bytes read per step when streaming a multi-hundred-MB JSON array of corpus rows.
STREAM_CHUNK_BYTES = 8 << 20


def _iter_json_array_objects(path: Path) -> Iterator[dict[str, object]]:
    """Yield the objects of a JSON array too large to parse in one piece.

    The read position is an index into the buffer; re-slicing after every object would copy the buffer per object.
    """
    decoder = json.JSONDecoder()
    buffer = ""
    position = 0
    started = False
    with path.open(encoding="utf-8") as handle:
        while True:
            chunk = handle.read(STREAM_CHUNK_BYTES)
            buffer = buffer[position:] + chunk
            position = 0
            if not started:
                stripped = buffer.lstrip()
                if not stripped:
                    if not chunk:
                        return
                    buffer = stripped
                    continue
                if not stripped.startswith("["):
                    raise ValueError(f"{path} is not a JSON array")
                buffer, started = stripped[1:], True
            while True:
                while position < len(buffer) and buffer[position] in " \t\r\n,":
                    position += 1
                if position >= len(buffer) or buffer[position] == "]":
                    break
                try:
                    obj, position = decoder.raw_decode(buffer, position)
                except ValueError:
                    # The object is cut off at the chunk boundary; read more before retrying.
                    break
                else:
                    yield obj
            if not chunk:
                return


def load_privasis_profiles(path: Path) -> dict[str, dict[str, object]]:
    """Load `record_id -> profile` from either on-disk Privasis shape, caching the expensive one.

    Accepts a `{record_id: profile}` mapping (`*_profiles.json`) or a JSON array of raw corpus rows whose
    `row["profile"]` is a JSON string wrapping `{"profile": {...}}`; arrays are streamed and cached next
    to the source as `<stem>_profiles.json`.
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
        record_id = row.get("id")
        raw_profile = row.get("profile")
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
    temporary.write_text(
        json.dumps(profile_by_id, ensure_ascii=False), encoding="utf-8"
    )
    os.replace(temporary, cache_path)
    return profile_by_id


def _cleaned_identity(
    profile: Mapping[str, object], language: str, script: str
) -> dict[str, str | None]:
    """The profile's cleaned name, e-mail and phone per label; None where absent or beyond repair."""
    return {
        label: (
            None
            if (raw := profile.get(key)) in (None, "")
            else clean_value(label, raw, language, script)
        )
        for label, key in PRIVASIS_KEY_BY_LABEL.items()
    }


def _rejection(cleaned_by_label: Mapping[str, str | None], built: ProfileSet) -> str | None:
    """Why a cleaned identity cannot join the set, or None when it can."""
    if cleaned_by_label["GIVENNAME"] is None or cleaned_by_label["SURNAME"] is None:
        return "name_failed_cleaning"
    if cleaned_by_label["EMAIL"] is None:
        return "email_failed_cleaning"
    if f"{cleaned_by_label['GIVENNAME']} {cleaned_by_label['SURNAME']}" in built.names:
        return "duplicate_name"
    if built.taken("email", cleaned_by_label["EMAIL"]):
        return "duplicate_email"
    return None


class _Queue:
    """Pre-drawn fallback values, handed out in order."""

    def __init__(self, values: Sequence[str]) -> None:
        self.values = values
        self.cursor = 0

    def take(self, skip: Collection[str] = ()) -> str | None:
        """The next value not in `skip`, or None once the queue is spent."""
        while self.cursor < len(self.values) and self.values[self.cursor] in skip:
            self.cursor += 1
        if self.cursor >= len(self.values):
            return None
        self.cursor += 1
        return self.values[self.cursor - 1]


def privasis_profiles(
    profile_by_id: Mapping[str, Mapping[str, object]],
    fallback_pools: Mapping[str, Sequence[str]],
    total: int,
    rng: np.random.Generator,
    group: str,
    profile_language: str,
) -> tuple[list[dict[str, object]], ProfileTally]:
    """Build contact profiles from Privasis-Zero profiles, backfilling what the source lacks.

    `fallback_pools` supplies every credit card and the phone of any profile whose own number was taken;
    `profile_language` "en" forces ASCII names, anything else accepts every script.
    """
    profile_script = "Latn" if profile_language == "en" else "Any"
    # Phones are only needed for collisions, but the source recycles numbers heavily, so reserve a full queue.
    cards = _Queue(draw_without_replacement(fallback_pools["CREDITCARDNUMBER"], total, rng))
    phones = _Queue(draw_without_replacement(fallback_pools["TELEPHONENUM"], total, rng))
    used_ips: set[str] = set()
    built = ProfileSet(unique_fields=("email", "phone_number"))

    record_ids = sorted(profile_by_id)
    for record_id in built.candidates(record_ids, total, rng):
        profile = profile_by_id[record_id]
        cleaned_by_label = _cleaned_identity(profile, profile_language, profile_script)
        rejection = _rejection(cleaned_by_label, built)
        if rejection is not None:
            built.tally.reject(rejection)
            continue

        synthesized = [IP_FIELD, "credit_card_number"]
        phone = cleaned_by_label["TELEPHONENUM"]
        if phone is None or built.taken("phone_number", phone):
            phone = phones.take(skip=built.used_by_field["phone_number"])
            if phone is None:
                raise RuntimeError(
                    "exhausted the OpenPII phone pool while backfilling Privasis profiles"
                )
            synthesized.append("phone_number")

        # Privasis has no language column; `native_language` is the axis the English / non-English split is cut on.
        native_language = (
            str(profile.get("native_language", "unknown")).strip().lower() or "unknown"
        )
        built.add(contact_profile(
            f"privasis_{record_id[:16]}",
            source="privasis",
            group=group,
            language=native_language,
            script=profile_script,
            given_name=cleaned_by_label["GIVENNAME"],
            last_name=cleaned_by_label["SURNAME"],
            # The source gender is the one signal coherent with the name.
            sex=sex_for({"profile_id": record_id, "sex": profile.get("sex")}),
            email=cleaned_by_label["EMAIL"],
            phone_number=phone,
            credit_card_number=cards.take(),
            ip=synth_ipv4(rng, used_ips),
            synthesized=synthesized,
        ))
    return built.require(
        total,
        f"{len(record_ids):,} candidates; supply a larger --privasis-profiles-path",
    )
