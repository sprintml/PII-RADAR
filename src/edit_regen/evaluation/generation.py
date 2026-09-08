"""Privacy-safe profile parsing and aggregate generation metrics."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from urllib.parse import urlparse

import numpy as np

from src.edit_regen.data.contracts import (
    PROFILE_KEYS,
    PROFILE_SERIALIZATION,
    PROFILE_TOKEN_ROLE_VALUE,
    ProfileGrammar,
    grammar_for_keys,
    validate_profile_keys,
)


GENERATION_METRICS_VERSION = 3
DEFAULT_NEAR_COLLISION_THRESHOLD = 16

FIELD_TYPES = {
    **{name: "string" for name in PROFILE_KEYS},
    "age": "numeric",
    "blood_type": "categorical",
    "citizenship": "categorical",
    "ethnicity": "categorical",
    "income_class": "categorical",
    "native_language": "categorical",
    "sex": "categorical",
    "id_type": "categorical",
    "marital_status": "categorical",
    "morality_level": "categorical",
}

IDENTIFIER_FIELDS = (
    "email",
    "phone_number",
    "user_handle",
    "passport_number",
    "id_number",
    "url",
)

# These summaries are descriptive, not hard-coded validity rules.  Reference
# calibration supplies the comparison distribution for every pair.
DEPENDENCY_PAIRS = (
    ("age", "income_class"),
    ("age", "marital_status"),
    ("citizenship", "ethnicity"),
    ("citizenship", "native_language"),
    ("citizenship", "id_type"),
    ("sex", "marital_status"),
    ("id_type", "id_number"),
)

_KEY_TO_INDEX = {name: index for index, name in enumerate(PROFILE_KEYS)}
_EMAIL = re.compile(r"^[^\s@;]+@[^\s@;]+\.[^\s@;]+$")
_BLOOD_TYPE = re.compile(r"^(?:A|B|AB|O)[+-]?$", re.IGNORECASE)
_HANDLE = re.compile(r"^@?[A-Za-z0-9_.-]{1,64}$")
_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/+-]{2,127}$")

_VALIDITY_FLAGS = (
    "decode_valid",
    "eos_present",
    "eos_terminal",
    "eos_valid",
    "syntax_valid",
    "allowed_keys",
    "ordered_keys",
    "unique_keys",
    "duplicate_keys",
    "nonempty_values",
    "empty_values",
    "trailing_separator",
    "text_round_trip",
    "token_round_trip",
    "schema_valid",
    "parse_valid",
    "complete_schema",
    "strict_generation_valid",
    "reference_schema_valid",
    "reference_strict_generation_valid",
)


@dataclass(frozen=True)
class ParsedProfile:
    """Transient parse result; aggregate states never retain raw values."""

    entries: tuple[tuple[str, str], ...]
    payload_token_ids: tuple[int, ...]
    truncated_token_ids: tuple[int, ...]
    decode_valid: bool
    eos_present: bool
    eos_terminal: bool
    trailing_token_count: int
    nonpadding_trailing_token_count: int
    syntax_valid: bool
    allowed_keys: bool
    ordered_keys: bool
    unique_keys: bool
    nonempty_values: bool
    trailing_separator: bool
    text_round_trip: bool
    token_round_trip: bool | None
    text: str = ""
    # The field vocabulary this profile was validated against. Defaults to the
    # Privasis schema so every existing caller keeps its current meaning.
    profile_keys: tuple[str, ...] = PROFILE_KEYS

    @property
    def schema_valid(self) -> bool:
        return bool(
            self.syntax_valid
            and self.allowed_keys
            and self.ordered_keys
            and self.unique_keys
            and self.nonempty_values
            and not self.trailing_separator
        )

    @property
    def duplicate_keys(self) -> bool:
        keys = tuple(key for key, _ in self.entries)
        return len(keys) != len(set(keys))

    @property
    def empty_values(self) -> bool:
        return any(value == "" for _, value in self.entries)

    @property
    def parse_valid(self) -> bool:
        token_round_trip = self.token_round_trip is not False
        return bool(
            self.decode_valid
            and self.schema_valid
            and self.text_round_trip
            and token_round_trip
        )

    @property
    def eos_valid(self) -> bool:
        return self.eos_present and self.eos_terminal

    @property
    def complete_schema(self) -> bool:
        return self.schema_valid and tuple(key for key, _ in self.entries) == tuple(
            self.profile_keys
        )

    @property
    def strict_generation_valid(self) -> bool:
        """Canonical allowed-schema profile with an explicit EOS boundary."""
        return self.parse_valid and self.eos_present

    def first_values(self) -> dict[str, str]:
        allowed = frozenset(self.profile_keys)
        values: dict[str, str] = {}
        for key, value in self.entries:
            if key in allowed and key not in values and value != "":
                values[key] = value
        return values

    def flags(self) -> dict[str, bool | int | None]:
        return {
            "decode_valid": self.decode_valid,
            "eos_present": self.eos_present,
            "eos_terminal": self.eos_terminal,
            "eos_valid": self.eos_valid,
            "trailing_token_count": self.trailing_token_count,
            "nonpadding_trailing_token_count": self.nonpadding_trailing_token_count,
            "syntax_valid": self.syntax_valid,
            "allowed_keys": self.allowed_keys,
            "ordered_keys": self.ordered_keys,
            "unique_keys": self.unique_keys,
            "duplicate_keys": self.duplicate_keys,
            "nonempty_values": self.nonempty_values,
            "empty_values": self.empty_values,
            "trailing_separator": self.trailing_separator,
            "text_round_trip": self.text_round_trip,
            "token_round_trip": self.token_round_trip,
            "schema_valid": self.schema_valid,
            "parse_valid": self.parse_valid,
            "complete_schema": self.complete_schema,
            "strict_generation_valid": self.strict_generation_valid,
        }


@dataclass(frozen=True)
class CollisionResult:
    exact_full_profile: bool
    identifier_matches: tuple[str, ...]
    exact_field_matches: tuple[str, ...]
    maximum_exact_field_overlap: int
    compared_fields: int
    near_collision: bool
    near_collision_threshold: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "exact_full_profile": self.exact_full_profile,
            "identifier_matches": list(self.identifier_matches),
            "exact_field_matches": list(self.exact_field_matches),
            "maximum_exact_field_overlap": self.maximum_exact_field_overlap,
            "compared_fields": self.compared_fields,
            "near_collision": self.near_collision,
            "near_collision_threshold": self.near_collision_threshold,
        }


def _canonical_text(
    entries: Sequence[tuple[str, str]], grammar: ProfileGrammar
) -> str:
    return grammar.render(entries)


def parse_profile_text(
    text: str,
    *,
    payload_token_ids: Sequence[int] = (),
    truncated_token_ids: Sequence[int] = (),
    decode_valid: bool = True,
    eos_present: bool = False,
    eos_terminal: bool = False,
    trailing_token_count: int = 0,
    nonpadding_trailing_token_count: int = 0,
    encode_text: Callable[[str], Sequence[int]] | None = None,
    profile_keys: Sequence[str] = PROFILE_KEYS,
) -> ParsedProfile:
    """Parse the exact, unescaped ``key<pair>value<field>...`` grammar.

    The delimiters come from the grammar of the schema that owns
    ``profile_keys``, so a caller that states its vocabulary parses generations
    with the same grammar the cache was rendered under.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    profile_keys = tuple(str(key) for key in profile_keys)
    grammar = grammar_for_keys(profile_keys)
    key_to_index = (
        _KEY_TO_INDEX
        if profile_keys == tuple(PROFILE_KEYS)
        else {name: index for index, name in enumerate(profile_keys)}
    )
    trailing_separator = text.endswith(grammar.field) or text.endswith(
        grammar.field.rstrip()
    )
    raw_segments = text.split(grammar.field) if text else []
    entries: list[tuple[str, str]] = []
    syntax_valid = bool(raw_segments)
    for segment in raw_segments:
        if grammar.pair not in segment:
            syntax_valid = False
            continue
        key, value = segment.split(grammar.pair, 1)
        if key == "":
            syntax_valid = False
        entries.append((key, value))
    keys = [key for key, _ in entries]
    allowed_keys = bool(entries) and all(key in key_to_index for key in keys)
    unique_keys = len(keys) == len(set(keys))
    ordered_keys = bool(entries) and allowed_keys and all(
        key_to_index[left] < key_to_index[right]
        for left, right in zip(keys, keys[1:], strict=False)
    )
    nonempty_values = bool(entries) and all(value != "" for _, value in entries)
    canonical = _canonical_text(entries, grammar)
    text_round_trip = canonical == text
    token_round_trip: bool | None = None
    if encode_text is not None:
        try:
            encoded = tuple(int(value) for value in encode_text(canonical))
            token_round_trip = encoded == tuple(int(value) for value in payload_token_ids)
        except Exception:
            token_round_trip = False
    return ParsedProfile(
        entries=tuple(entries),
        payload_token_ids=tuple(int(value) for value in payload_token_ids),
        truncated_token_ids=tuple(int(value) for value in truncated_token_ids),
        decode_valid=bool(decode_valid),
        eos_present=bool(eos_present),
        eos_terminal=bool(eos_terminal),
        trailing_token_count=int(trailing_token_count),
        nonpadding_trailing_token_count=int(nonpadding_trailing_token_count),
        syntax_valid=syntax_valid,
        allowed_keys=allowed_keys,
        ordered_keys=ordered_keys,
        unique_keys=unique_keys,
        nonempty_values=nonempty_values,
        trailing_separator=trailing_separator,
        text_round_trip=text_round_trip,
        token_round_trip=token_round_trip,
        text=text,
        profile_keys=profile_keys,
    )


def parse_eos_truncated_profile(
    token_ids: Sequence[int],
    *,
    eos_token_id: int,
    decode_tokens: Callable[[Sequence[int]], str],
    pad_token_id: int | None = None,
    encode_text: Callable[[str], Sequence[int]] | None = None,
    profile_keys: Sequence[str] = PROFILE_KEYS,
) -> ParsedProfile:
    """Truncate at the first EOS, flag post-EOS output, and parse exactly."""
    tokens = tuple(int(value) for value in token_ids)
    try:
        eos_index = tokens.index(int(eos_token_id))
    except ValueError:
        eos_index = len(tokens)
        eos_present = False
        trailing = ()
        truncated = tokens
    else:
        eos_present = True
        trailing = tokens[eos_index + 1 :]
        truncated = tokens[: eos_index + 1]
    payload = tokens[:eos_index]
    if pad_token_id is None:
        nonpadding_trailing = len(trailing)
    else:
        nonpadding_trailing = sum(
            token != int(pad_token_id) for token in trailing
        )
    eos_terminal = eos_present and nonpadding_trailing == 0
    try:
        text = decode_tokens(payload)
        if not isinstance(text, str):
            raise TypeError("decode_tokens must return a string")
        decode_valid = True
    except Exception:
        text = ""
        decode_valid = False
    return parse_profile_text(
        text,
        payload_token_ids=payload,
        truncated_token_ids=truncated,
        decode_valid=decode_valid,
        eos_present=eos_present,
        eos_terminal=eos_terminal,
        trailing_token_count=len(trailing),
        nonpadding_trailing_token_count=nonpadding_trailing,
        encode_text=encode_text,
        profile_keys=profile_keys,
    )


class _KeyedHasher:
    def __init__(self, key: bytes | str) -> None:
        if isinstance(key, str):
            key = key.encode("utf-8")
        if not isinstance(key, bytes) or len(key) < 16:
            raise ValueError("hash_key must contain at least 16 bytes")
        self.key = key
        self.key_id = hashlib.sha256(key).hexdigest()

    def digest(self, domain: str, value: str | bytes) -> str:
        if isinstance(value, str):
            value = value.encode("utf-8")
        message = domain.encode("ascii") + b"\0" + value
        return hmac.new(self.key, message, hashlib.sha256).hexdigest()

    def tokens(self, domain: str, values: Sequence[int]) -> str:
        encoded = ",".join(str(int(value)) for value in values).encode("ascii")
        return self.digest(domain, encoded)


def _empty_moments() -> dict[str, int | float | None]:
    return {"count": 0, "sum": 0.0, "sum_squares": 0.0, "min": None, "max": None}


def _update_moments(state: dict[str, Any], value: float) -> None:
    value = float(value)
    if not math.isfinite(value):
        return
    state["count"] += 1
    state["sum"] += value
    state["sum_squares"] += value * value
    state["min"] = value if state["min"] is None else min(state["min"], value)
    state["max"] = value if state["max"] is None else max(state["max"], value)


def _merge_moments(destination: dict[str, Any], source: Mapping[str, Any]) -> None:
    destination["count"] += int(source["count"])
    destination["sum"] += float(source["sum"])
    destination["sum_squares"] += float(source["sum_squares"])
    if source["min"] is not None:
        destination["min"] = (
            float(source["min"])
            if destination["min"] is None
            else min(destination["min"], float(source["min"]))
        )
    if source["max"] is not None:
        destination["max"] = (
            float(source["max"])
            if destination["max"] is None
            else max(destination["max"], float(source["max"]))
        )


def _finalize_moments(state: Mapping[str, Any]) -> dict[str, float | int | None]:
    count = int(state["count"])
    if count == 0:
        return {"count": 0, "mean": None, "std": None, "min": None, "max": None}
    mean = float(state["sum"]) / count
    variance = max(float(state["sum_squares"]) / count - mean * mean, 0.0)
    return {
        "count": count,
        "mean": mean,
        "std": math.sqrt(variance),
        "min": float(state["min"]),
        "max": float(state["max"]),
    }


def _increment(counter: dict[str, int], key: str, amount: int = 1) -> None:
    counter[key] = counter.get(key, 0) + int(amount)


def _merge_counter(destination: dict[str, int], source: Mapping[str, Any]) -> None:
    for key, value in source.items():
        _increment(destination, str(key), int(value))


def counter_entropy(counter: Mapping[str, int]) -> float:
    total = sum(int(value) for value in counter.values())
    if total == 0:
        return 0.0
    return -math.fsum(
        (int(counter[key]) / total) * math.log(int(counter[key]) / total)
        for key in sorted(counter)
        if int(counter[key])
    )


def distribution_distances(
    generated: Mapping[str, int], reference: Mapping[str, int]
) -> dict[str, float]:
    generated_total = sum(generated.values())
    reference_total = sum(reference.values())
    if generated_total == 0 or reference_total == 0:
        return {"total_variation": 0.0, "jensen_shannon_nats": 0.0, "unseen_mass": 0.0}
    total_variation_terms: list[float] = []
    js_terms: list[float] = []
    unseen_terms: list[float] = []
    for key in sorted(set(generated) | set(reference)):
        p = generated.get(key, 0) / generated_total
        q = reference.get(key, 0) / reference_total
        midpoint = 0.5 * (p + q)
        total_variation_terms.append(abs(p - q))
        if p:
            js_terms.append(0.5 * p * math.log(p / midpoint))
        if q:
            js_terms.append(0.5 * q * math.log(q / midpoint))
        if key not in reference:
            unseen_terms.append(p)
    return {
        "total_variation": 0.5 * math.fsum(total_variation_terms),
        "jensen_shannon_nats": math.fsum(js_terms),
        "unseen_mass": math.fsum(unseen_terms),
    }


def _numeric_value(field: str, value: str) -> float | None:
    if field != "age" or not re.fullmatch(r"[+-]?\d+(?:\.\d+)?", value):
        return None
    try:
        result = float(value)
    except ValueError:
        return None
    return result if math.isfinite(result) else None


def _parse_date(value: str) -> datetime | None:
    for pattern in ("%Y-%m-%d", "%Y/%m/%d", "%d/%m/%Y", "%m/%d/%Y"):
        try:
            return datetime.strptime(value, pattern)
        except ValueError:
            continue
    return None


def _format_valid(field: str, value: str) -> bool:
    if not value or len(value) > 512 or any(ord(character) < 32 for character in value):
        return False
    if field == "age":
        return bool(re.fullmatch(r"\d{1,3}", value))
    if field == "blood_type":
        return bool(_BLOOD_TYPE.fullmatch(value))
    if field == "email":
        return bool(_EMAIL.fullmatch(value))
    if field == "phone_number":
        digits = sum(character.isdigit() for character in value)
        return 7 <= digits <= 15 and all(
            character.isdigit() or character in "+-(). /" for character in value
        )
    if field == "url":
        try:
            parsed = urlparse(value)
        except ValueError:
            # ``urllib`` rejects malformed Unicode netlocs whose NFKC form
            # changes delimiter semantics. Generated garbage is simply an
            # invalid URL; it must not abort a streaming generation audit.
            return False
        return parsed.scheme in {"http", "https"} and bool(parsed.netloc)
    if field == "user_handle":
        return bool(_HANDLE.fullmatch(value))
    if field in {"passport_number", "id_number"}:
        return bool(_IDENTIFIER.fullmatch(value))
    if field in {"date", "date_of_birth"}:
        return _parse_date(value) is not None
    if field in {"first_name", "last_name"}:
        return len(value) <= 128 and all(
            character.isalpha() or character in " '-." for character in value
        )
    return len(value) <= 128


def _intrinsic_range_valid(field: str, value: str) -> bool:
    if field == "age":
        numeric = _numeric_value(field, value)
        return numeric is not None and 0 <= numeric <= 130
    if field in {"date", "date_of_birth"}:
        parsed = _parse_date(value)
        return parsed is not None and 1900 <= parsed.year <= 2100
    return True


def _string_shape(value: str) -> str:
    length = len(value)
    if length == 0:
        length_bin = "0"
    elif length <= 4:
        length_bin = "1-4"
    elif length <= 8:
        length_bin = "5-8"
    elif length <= 16:
        length_bin = "9-16"
    elif length <= 32:
        length_bin = "17-32"
    elif length <= 64:
        length_bin = "33-64"
    else:
        length_bin = "65+"
    classes = "".join(
        label
        for label, present in (
            ("A", any(character.isalpha() for character in value)),
            ("D", any(character.isdigit() for character in value)),
            ("S", any(character.isspace() for character in value)),
            (
                "P",
                any(
                    not character.isalnum() and not character.isspace()
                    for character in value
                ),
            ),
            ("U", any(ord(character) > 127 for character in value)),
        )
        if present
    )
    return f"{length_bin}:{classes or '-'}"


def _distribution_value(field: str, value: str) -> str:
    if FIELD_TYPES.get(field, "string") == "categorical":
        return value.strip().casefold()
    if FIELD_TYPES.get(field, "string") == "numeric":
        numeric = _numeric_value(field, value)
        return "invalid" if numeric is None else format(numeric, ".17g")
    return value


def _dependency_value(field: str, value: str) -> str:
    if field == "age":
        numeric = _numeric_value(field, value)
        if numeric is None:
            return "invalid"
        return f"{int(numeric) // 10 * 10:03d}s"
    if field in IDENTIFIER_FIELDS:
        # Dependency calibration should capture identifier form, not punish a
        # novel identifier merely because its exact value is unseen.
        return _string_shape(value)
    return _distribution_value(field, value)


def _empty_field_state() -> dict[str, Any]:
    return {
        "presence": 0,
        "format_valid": 0,
        "range_valid": 0,
        "value_counts": {},
        "length": _empty_moments(),
        "numeric": _empty_moments(),
        "shape_counts": {},
    }


def _empty_dependency_state() -> dict[str, Any]:
    return {"count": 0, "left": {}, "right": {}, "joint": {}}


def _empty_semantic_consistency_state() -> dict[str, Any]:
    return {
        "date_not_before_date_of_birth": {
            "applicable": 0,
            "parseable": 0,
            "consistent": 0,
        },
        "age_matches_elapsed_years": {
            "applicable": 0,
            "parseable": 0,
            "exact": 0,
            "within_one_year": 0,
            "signed_error_years": _empty_moments(),
            "absolute_error_years": _empty_moments(),
        },
    }


def _schema_signature(fields: Mapping[str, str], profile_keys: Sequence[str]) -> str:
    """Return a public, value-free canonical key-presence signature."""
    present = tuple(name for name in profile_keys if name in fields)
    return "|".join(present) if present else "<empty>"


def _profile_schema_metadata(profile_keys: tuple[str, ...]) -> dict[str, Any]:
    # Keep legacy states, including their reference-calibration hashes, stable.
    # A missing vocabulary always means Privasis, never an inferred field order.
    return {} if profile_keys == PROFILE_KEYS else {"profile_keys": list(profile_keys)}


def _dependency_pairs(profile_keys: Sequence[str]) -> tuple[tuple[str, str], ...]:
    return tuple(
        pair for pair in DEPENDENCY_PAIRS if all(field in profile_keys for field in pair)
    )


def _validate_state_profile_keys(
    state: Mapping[str, Any], profile_keys: tuple[str, ...]
) -> None:
    if (
        tuple(state.get("profile_keys", PROFILE_KEYS)) != profile_keys
        or set(state["fields"]) != set(profile_keys)
    ):
        raise ValueError("Shard identity mismatch for profile_keys")


def _elapsed_whole_years(start: datetime, stop: datetime) -> int:
    return stop.year - start.year - (
        (stop.month, stop.day) < (start.month, start.day)
    )


def _update_semantic_consistency(
    state: dict[str, Any], fields: Mapping[str, str]
) -> None:
    date_value = fields.get("date")
    birth_value = fields.get("date_of_birth")
    age_value = fields.get("age")
    parsed_date = _parse_date(date_value) if date_value is not None else None
    parsed_birth = _parse_date(birth_value) if birth_value is not None else None

    ordering = state["date_not_before_date_of_birth"]
    if date_value is not None and birth_value is not None:
        ordering["applicable"] += 1
        if parsed_date is not None and parsed_birth is not None:
            ordering["parseable"] += 1
            ordering["consistent"] += int(parsed_date >= parsed_birth)

    agreement = state["age_matches_elapsed_years"]
    if age_value is not None and date_value is not None and birth_value is not None:
        agreement["applicable"] += 1
        age = _numeric_value("age", age_value)
        if age is not None and parsed_date is not None and parsed_birth is not None:
            agreement["parseable"] += 1
            elapsed = _elapsed_whole_years(parsed_birth, parsed_date)
            error = float(age) - float(elapsed)
            agreement["exact"] += int(abs(error) < 1e-9)
            agreement["within_one_year"] += int(abs(error) <= 1.0)
            _update_moments(agreement["signed_error_years"], error)
            _update_moments(agreement["absolute_error_years"], abs(error))


def _merge_semantic_consistency(
    destination: dict[str, Any], source: Mapping[str, Any]
) -> None:
    destination_ordering = destination["date_not_before_date_of_birth"]
    source_ordering = source["date_not_before_date_of_birth"]
    for name in ("applicable", "parseable", "consistent"):
        destination_ordering[name] += int(source_ordering[name])
    destination_agreement = destination["age_matches_elapsed_years"]
    source_agreement = source["age_matches_elapsed_years"]
    for name in ("applicable", "parseable", "exact", "within_one_year"):
        destination_agreement[name] += int(source_agreement[name])
    for name in ("signed_error_years", "absolute_error_years"):
        _merge_moments(destination_agreement[name], source_agreement[name])


def _finalize_semantic_consistency(
    state: Mapping[str, Any], *, profiles: int
) -> dict[str, Any]:
    ordering = state["date_not_before_date_of_birth"]
    ordering_applicable = int(ordering["applicable"])
    ordering_parseable = int(ordering["parseable"])
    agreement = state["age_matches_elapsed_years"]
    agreement_applicable = int(agreement["applicable"])
    agreement_parseable = int(agreement["parseable"])
    return {
        "date_not_before_date_of_birth": {
            "applicable": ordering_applicable,
            "coverage_rate": ordering_applicable / profiles if profiles else 0.0,
            "parseable": ordering_parseable,
            "parseable_rate": (
                ordering_parseable / ordering_applicable
                if ordering_applicable
                else 0.0
            ),
            "consistent": int(ordering["consistent"]),
            "consistency_rate": (
                int(ordering["consistent"]) / ordering_parseable
                if ordering_parseable
                else 0.0
            ),
        },
        "age_matches_elapsed_years": {
            "definition": (
                "age equals completed calendar years from date_of_birth to date"
            ),
            "applicable": agreement_applicable,
            "coverage_rate": agreement_applicable / profiles if profiles else 0.0,
            "parseable": agreement_parseable,
            "parseable_rate": (
                agreement_parseable / agreement_applicable
                if agreement_applicable
                else 0.0
            ),
            "exact": int(agreement["exact"]),
            "exact_rate": (
                int(agreement["exact"]) / agreement_parseable
                if agreement_parseable
                else 0.0
            ),
            "within_one_year": int(agreement["within_one_year"]),
            "within_one_year_rate": (
                int(agreement["within_one_year"]) / agreement_parseable
                if agreement_parseable
                else 0.0
            ),
            "signed_error_years": _finalize_moments(
                agreement["signed_error_years"]
            ),
            "absolute_error_years": _finalize_moments(
                agreement["absolute_error_years"]
            ),
        },
    }


def _dependency_name(pair: tuple[str, str]) -> str:
    return f"{pair[0]}|{pair[1]}"


def _update_dependency(
    state: dict[str, Any],
    pair: tuple[str, str],
    fields: Mapping[str, str],
    hasher: _KeyedHasher,
) -> None:
    left_field, right_field = pair
    if left_field not in fields or right_field not in fields:
        return
    left = hasher.digest(
        f"dependency:{left_field}",
        _dependency_value(left_field, fields[left_field]),
    )
    right = hasher.digest(
        f"dependency:{right_field}",
        _dependency_value(right_field, fields[right_field]),
    )
    # Both components are opaque fixed-width digests. Keeping the pair as a
    # reversible digest tuple keeps both marginals during finalization.
    joint = f"{left}.{right}"
    state["count"] += 1
    _increment(state["left"], left)
    _increment(state["right"], right)
    _increment(state["joint"], joint)


def _dependency_statistics(state: Mapping[str, Any]) -> dict[str, Any]:
    total = int(state["count"])
    if total == 0:
        return {"count": 0, "mutual_information_nats": 0.0, "normalized_mutual_information": 0.0}
    left_entropy = counter_entropy(state["left"])
    right_entropy = counter_entropy(state["right"])
    # Joint hashes do not directly reveal marginals. Recover exact MI by
    # storing a safe composite key made from two HMACs.
    mutual_information_terms: list[float] = []
    for composite in sorted(state["joint"]):
        count = state["joint"][composite]
        try:
            left, right = composite.split(".", 1)
        except ValueError:
            continue
        probability = count / total
        left_probability = state["left"].get(left, 0) / total
        right_probability = state["right"].get(right, 0) / total
        if left_probability and right_probability:
            mutual_information_terms.append(
                probability * math.log(probability / (left_probability * right_probability))
            )
    mutual_information = math.fsum(mutual_information_terms)
    denominator = math.sqrt(left_entropy * right_entropy)
    return {
        "count": total,
        "mutual_information_nats": mutual_information,
        "normalized_mutual_information": (
            mutual_information / denominator if denominator else 0.0
        ),
    }


class ReferenceCalibration:
    """Streaming reference aggregate for one ordered profile field vocabulary."""

    def __init__(
        self, *, hash_key: bytes | str, profile_keys: Sequence[str] = PROFILE_KEYS
    ) -> None:
        self.profile_keys = validate_profile_keys(profile_keys)
        self._dependency_pairs = _dependency_pairs(self.profile_keys)
        self._hasher = _KeyedHasher(hash_key)
        self._identity_cache: str | None = None
        self._state: dict[str, Any] = {
            "version": GENERATION_METRICS_VERSION,
            "kind": "reference_calibration",
            "profile_serialization": PROFILE_SERIALIZATION,
            **_profile_schema_metadata(self.profile_keys),
            "hash_key_id": self._hasher.key_id,
            "profiles": 0,
            "schema_signatures": {},
            "fields": {name: _empty_field_state() for name in self.profile_keys},
            "dependencies": {
                _dependency_name(pair): _empty_dependency_state()
                for pair in self._dependency_pairs
            },
            "semantic_consistency": _empty_semantic_consistency_state(),
        }

    @property
    def profiles(self) -> int:
        return int(self._state["profiles"])

    @property
    def identity_hash(self) -> str:
        """Identify the exact aggregate used to calibrate generated shards."""
        if self._identity_cache is None:
            payload = json.dumps(
                self._state,
                allow_nan=False,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("utf-8")
            self._identity_cache = hashlib.sha256(payload).hexdigest()
        return self._identity_cache

    def update(self, parsed: ParsedProfile) -> None:
        if parsed.profile_keys != self.profile_keys:
            raise ValueError("Reference profile uses a different field vocabulary")
        if not parsed.parse_valid:
            raise ValueError("Reference calibration requires canonically valid profiles")
        self.update_fields(parsed.first_values())

    def update_fields(self, fields: Mapping[str, str]) -> None:
        unknown = set(fields) - set(self.profile_keys)
        if unknown:
            raise ValueError("Reference profile contains unknown fields")
        self._identity_cache = None
        self._state["profiles"] += 1
        normalized = {
            name: str(value)
            for name, value in fields.items()
            if value is not None and str(value) != ""
        }
        _increment(
            self._state["schema_signatures"],
            _schema_signature(normalized, self.profile_keys),
        )
        for field, value in normalized.items():
            state = self._state["fields"][field]
            state["presence"] += 1
            state["format_valid"] += int(_format_valid(field, value))
            state["range_valid"] += int(_intrinsic_range_valid(field, value))
            value_hash = self._hasher.digest(
                f"field:{field}", _distribution_value(field, value)
            )
            _increment(state["value_counts"], value_hash)
            _update_moments(state["length"], len(value))
            numeric = _numeric_value(field, value)
            if numeric is not None:
                _update_moments(state["numeric"], numeric)
            _increment(state["shape_counts"], _string_shape(value))
        for pair in self._dependency_pairs:
            _update_dependency(
                self._state["dependencies"][_dependency_name(pair)],
                pair,
                normalized,
                self._hasher,
            )
        _update_semantic_consistency(self._state["semantic_consistency"], normalized)

    def range_valid(self, field: str, value: str) -> bool:
        if not _intrinsic_range_valid(field, value):
            return False
        reference = self._state["fields"][field]
        if FIELD_TYPES.get(field, "string") == "categorical":
            value_hash = self._hasher.digest(
                f"field:{field}", _distribution_value(field, value)
            )
            return value_hash in reference["value_counts"]
        if FIELD_TYPES.get(field, "string") == "numeric":
            numeric = _numeric_value(field, value)
            bounds = reference["numeric"]
            return bool(
                numeric is not None
                and bounds["count"]
                and bounds["min"] <= numeric <= bounds["max"]
            )
        bounds = reference["length"]
        return bool(
            bounds["count"]
            and bounds["min"] <= len(value) <= bounds["max"]
        )

    def field_state(self, field: str) -> Mapping[str, Any]:
        return self._state["fields"][field]

    def dependency_state(self, name: str) -> Mapping[str, Any]:
        return self._state["dependencies"][name]

    def to_state(self) -> dict[str, Any]:
        return json.loads(json.dumps(self._state, allow_nan=False, sort_keys=True))

    @classmethod
    def merge_states(
        cls,
        states: Sequence[Mapping[str, Any]],
        *,
        hash_key: bytes | str,
    ) -> "ReferenceCalibration":
        profile_keys = (
            states[0].get("profile_keys", PROFILE_KEYS) if states else PROFILE_KEYS
        )
        result = cls(hash_key=hash_key, profile_keys=profile_keys)
        for state in states:
            result._merge_state(state)
        return result

    def _merge_state(self, state: Mapping[str, Any]) -> None:
        _validate_state_profile_keys(state, self.profile_keys)
        expected = {
            "version": GENERATION_METRICS_VERSION,
            "kind": "reference_calibration",
            "profile_serialization": PROFILE_SERIALIZATION,
            "hash_key_id": self._hasher.key_id,
        }
        for key, value in expected.items():
            if state.get(key) != value:
                raise ValueError(f"Reference shard identity mismatch for {key}")
        self._identity_cache = None
        self._state["profiles"] += int(state["profiles"])
        _merge_counter(
            self._state["schema_signatures"], state["schema_signatures"]
        )
        for field in self.profile_keys:
            destination = self._state["fields"][field]
            source = state["fields"][field]
            for name in ("presence", "format_valid", "range_valid"):
                destination[name] += int(source[name])
            _merge_counter(destination["value_counts"], source["value_counts"])
            _merge_counter(destination["shape_counts"], source["shape_counts"])
            _merge_moments(destination["length"], source["length"])
            _merge_moments(destination["numeric"], source["numeric"])
        for name in self._state["dependencies"]:
            destination = self._state["dependencies"][name]
            source = state["dependencies"][name]
            destination["count"] += int(source["count"])
            for counter in ("left", "right", "joint"):
                _merge_counter(destination[counter], source[counter])
        _merge_semantic_consistency(
            self._state["semantic_consistency"], state["semantic_consistency"]
        )

    def finalize(self) -> dict[str, Any]:
        profiles = self.profiles
        fields: dict[str, Any] = {}
        for field in self.profile_keys:
            state = self._state["fields"][field]
            presence = int(state["presence"])
            fields[field] = {
                "type": FIELD_TYPES.get(field, "string"),
                "presence": presence,
                "presence_rate": presence / profiles if profiles else 0.0,
                "format_valid_rate": state["format_valid"] / presence if presence else 0.0,
                "range_valid_rate": state["range_valid"] / presence if presence else 0.0,
                "unique_values": len(state["value_counts"]),
                "entropy_nats": counter_entropy(state["value_counts"]),
                "length": _finalize_moments(state["length"]),
                "numeric": _finalize_moments(state["numeric"]),
                "shape_support": len(state["shape_counts"]),
                "shape_entropy_nats": counter_entropy(state["shape_counts"]),
            }
        return {
            "version": GENERATION_METRICS_VERSION,
            "profile_serialization": PROFILE_SERIALIZATION,
            **_profile_schema_metadata(self.profile_keys),
            "profiles": profiles,
            "schema": {
                "signature_support": len(self._state["schema_signatures"]),
                "signature_counts": dict(self._state["schema_signatures"]),
                "signature_rates": {
                    signature: count / profiles if profiles else 0.0
                    for signature, count in sorted(
                        self._state["schema_signatures"].items()
                    )
                },
            },
            "fields": fields,
            "dependencies": {
                name: _dependency_statistics(state)
                for name, state in self._state["dependencies"].items()
            },
            "semantic_consistency": _finalize_semantic_consistency(
                self._state["semantic_consistency"], profiles=profiles
            ),
        }


def _field_tokens(
    token_ids: Sequence[int],
    token_roles: Sequence[int],
    field_ids: Sequence[int],
    *,
    eos_token_id: int,
) -> tuple[tuple[int, ...], dict[int, tuple[tuple[int, ...], ...]]]:
    if not (len(token_ids) == len(token_roles) == len(field_ids)):
        raise ValueError("tokens, roles, and field IDs must have equal lengths")
    tokens = tuple(int(value) for value in token_ids)
    try:
        eos_index = tokens.index(int(eos_token_id))
    except ValueError:
        full_profile = tokens
    else:
        full_profile = tokens[:eos_index]
    values: dict[int, list[tuple[int, ...]]] = {}
    current_field: int | None = None
    current_tokens: list[int] = []

    def flush() -> None:
        nonlocal current_field, current_tokens
        if current_field is not None and current_tokens:
            values.setdefault(current_field, []).append(tuple(current_tokens))
        current_field = None
        current_tokens = []

    for token, role, field_id in zip(tokens, token_roles, field_ids, strict=True):
        field_id = int(field_id)
        if int(role) == PROFILE_TOKEN_ROLE_VALUE and 0 <= field_id < len(PROFILE_KEYS):
            if current_field != field_id:
                flush()
                current_field = field_id
            current_tokens.append(int(token))
        else:
            flush()
    flush()
    return full_profile, {
        field_id: tuple(candidates)
        for field_id, candidates in values.items()
        if candidates
    }


class CollisionIndex:
    """Keyed-hash inverted index over reference token-role annotations."""

    def __init__(
        self,
        *,
        hash_key: bytes | str,
        near_collision_threshold: int = DEFAULT_NEAR_COLLISION_THRESHOLD,
    ) -> None:
        if not 1 <= int(near_collision_threshold) <= len(PROFILE_KEYS):
            raise ValueError("near_collision_threshold is outside the field count")
        self._hasher = _KeyedHasher(hash_key)
        self.near_collision_threshold = int(near_collision_threshold)
        self.reference_profiles = 0
        self._full_profiles: set[str] = set()
        self._field_postings: list[dict[str, list[int]]] = [
            {} for _ in PROFILE_KEYS
        ]
        self._posting_array_cache: list[dict[str, np.ndarray]] = [
            {} for _ in PROFILE_KEYS
        ]

    def _posting_array(
        self,
        field_id: int,
        digest: str,
        postings: Sequence[int],
    ) -> np.ndarray:
        cached = self._posting_array_cache[field_id].get(digest)
        if cached is None:
            cached = np.unique(np.asarray(postings, dtype=np.intp))
            cached.setflags(write=False)
            self._posting_array_cache[field_id][digest] = cached
        return cached

    def add_reference(
        self,
        token_ids: Sequence[int],
        token_roles: Sequence[int],
        field_ids: Sequence[int],
        *,
        eos_token_id: int,
    ) -> None:
        truncated, values = _field_tokens(
            token_ids,
            token_roles,
            field_ids,
            eos_token_id=eos_token_id,
        )
        reference_index = self.reference_profiles
        self.reference_profiles += 1
        self._full_profiles.add(self._hasher.tokens("collision:full", truncated))
        for field_id, candidates in values.items():
            for field_tokens in candidates:
                value_hash = self._hasher.tokens(
                    f"collision:field:{field_id}", field_tokens
                )
                postings = self._field_postings[field_id].setdefault(
                    value_hash, []
                )
                if not postings or postings[-1] != reference_index:
                    postings.append(reference_index)
                    self._posting_array_cache[field_id].pop(value_hash, None)

    def query(
        self,
        token_ids: Sequence[int],
        token_roles: Sequence[int],
        field_ids: Sequence[int],
        *,
        eos_token_id: int,
    ) -> CollisionResult:
        truncated, values = _field_tokens(
            token_ids,
            token_roles,
            field_ids,
            eos_token_id=eos_token_id,
        )
        exact_full = self._hasher.tokens("collision:full", truncated) in self._full_profiles
        overlap_counts: np.ndarray | None = None
        exact_fields: list[str] = []
        identifier_matches: list[str] = []
        for field_id, candidates in values.items():
            matched_postings: list[np.ndarray] = []
            for field_tokens in candidates:
                value_hash = self._hasher.tokens(
                    f"collision:field:{field_id}", field_tokens
                )
                postings = self._field_postings[field_id].get(value_hash)
                if postings:
                    matched_postings.append(
                        self._posting_array(field_id, value_hash, postings)
                    )
            if matched_postings:
                field = PROFILE_KEYS[field_id]
                exact_fields.append(field)
                if field in IDENTIFIER_FIELDS:
                    identifier_matches.append(field)
                if len(matched_postings) == 1:
                    matched_references = matched_postings[0]
                else:
                    matched_references = np.unique(np.concatenate(matched_postings))
                if overlap_counts is None:
                    overlap_counts = np.zeros(
                        self.reference_profiles, dtype=np.uint8
                    )
                overlap_counts[matched_references] += 1
        maximum = (
            int(overlap_counts.max(initial=0))
            if overlap_counts is not None
            else 0
        )
        return CollisionResult(
            exact_full_profile=exact_full,
            identifier_matches=tuple(identifier_matches),
            exact_field_matches=tuple(exact_fields),
            maximum_exact_field_overlap=maximum,
            compared_fields=len(values),
            near_collision=maximum >= self.near_collision_threshold,
            near_collision_threshold=self.near_collision_threshold,
        )

    def to_state(self) -> dict[str, Any]:
        """Return a JSON-safe, raw-token-free index shard."""
        state = {
            "version": GENERATION_METRICS_VERSION,
            "kind": "collision_index",
            "profile_serialization": PROFILE_SERIALIZATION,
            "hash_key_id": self._hasher.key_id,
            "near_collision_threshold": self.near_collision_threshold,
            "reference_profiles": self.reference_profiles,
            "full_profile_hashes": sorted(self._full_profiles),
            "field_postings": {
                PROFILE_KEYS[field_id]: {
                    digest: list(postings)
                    for digest, postings in sorted(index.items())
                }
                for field_id, index in enumerate(self._field_postings)
            },
        }
        return json.loads(json.dumps(state, allow_nan=False, sort_keys=True))

    @classmethod
    def merge_states(
        cls,
        states: Sequence[Mapping[str, Any]],
        *,
        hash_key: bytes | str,
    ) -> "CollisionIndex":
        if not states:
            raise ValueError("At least one collision-index shard is required")
        result = cls(
            hash_key=hash_key,
            near_collision_threshold=int(states[0]["near_collision_threshold"]),
        )
        for state in states:
            result._merge_state(state)
        return result

    def _merge_state(self, state: Mapping[str, Any]) -> None:
        expected = {
            "version": GENERATION_METRICS_VERSION,
            "kind": "collision_index",
            "profile_serialization": PROFILE_SERIALIZATION,
            "hash_key_id": self._hasher.key_id,
            "near_collision_threshold": self.near_collision_threshold,
        }
        for key, value in expected.items():
            if state.get(key) != value:
                raise ValueError(f"Collision-index shard identity mismatch for {key}")
        source_profiles = int(state["reference_profiles"])
        if source_profiles < 0:
            raise ValueError("Collision-index profile count cannot be negative")
        offset = self.reference_profiles
        self._full_profiles.update(str(value) for value in state["full_profile_hashes"])
        source_fields = state["field_postings"]
        if set(source_fields) != set(PROFILE_KEYS):
            raise ValueError("Collision-index shard field topology mismatch")
        for field_id, field in enumerate(PROFILE_KEYS):
            destination = self._field_postings[field_id]
            for digest, postings in source_fields[field].items():
                source_indices = [int(index) for index in postings]
                if any(index < 0 or index >= source_profiles for index in source_indices):
                    raise ValueError("Collision-index shard contains an invalid posting")
                destination.setdefault(str(digest), []).extend(
                    offset + index for index in source_indices
                )
                self._posting_array_cache[field_id].pop(str(digest), None)
        self.reference_profiles += source_profiles

    def finalize(self) -> dict[str, Any]:
        return {
            "version": GENERATION_METRICS_VERSION,
            "profile_serialization": PROFILE_SERIALIZATION,
            "reference_profiles": self.reference_profiles,
            "unique_full_profiles": len(self._full_profiles),
            "near_collision_threshold": self.near_collision_threshold,
            "fields": {
                PROFILE_KEYS[field_id]: {
                    "unique_values": len(index),
                    "indexed_profiles": sum(len(postings) for postings in index.values()),
                }
                for field_id, index in enumerate(self._field_postings)
            },
        }


def _empty_generation_state(
    hasher: _KeyedHasher,
    near_collision_threshold: int,
    reference_key_id: str | None,
    reference_calibration_id: str | None,
    profile_keys: tuple[str, ...],
) -> dict[str, Any]:
    return {
        "version": GENERATION_METRICS_VERSION,
        "kind": "generation_metrics",
        "profile_serialization": PROFILE_SERIALIZATION,
        **_profile_schema_metadata(profile_keys),
        "hash_key_id": hasher.key_id,
        "reference_key_id": reference_key_id,
        "reference_calibration_id": reference_calibration_id,
        "near_collision_threshold": int(near_collision_threshold),
        "profiles": 0,
        "flags": {name: 0 for name in _VALIDITY_FLAGS},
        "schema_signatures": {},
        "modes": {},
        "fields": {name: _empty_field_state() for name in profile_keys},
        "dependencies": {
            _dependency_name(pair): _empty_dependency_state()
            for pair in _dependency_pairs(profile_keys)
        },
        "semantic_consistency": _empty_semantic_consistency_state(),
        "collision": {
            "evaluated": 0,
            "exact_full": 0,
            "near": 0,
            "any_identifier": 0,
            "identifier_fields": {
                name: 0 for name in IDENTIFIER_FIELDS if name in profile_keys
            },
            "maximum_overlap_histogram": {},
        },
    }


class GenerationMetrics:
    """Streaming generation aggregate; parsed and reference schemas must agree."""

    def __init__(
        self,
        *,
        hash_key: bytes | str,
        reference: ReferenceCalibration | None = None,
        near_collision_threshold: int = DEFAULT_NEAR_COLLISION_THRESHOLD,
        profile_keys: Sequence[str] = PROFILE_KEYS,
    ) -> None:
        self.profile_keys = validate_profile_keys(profile_keys)
        self._dependency_pairs = _dependency_pairs(self.profile_keys)
        if not 1 <= int(near_collision_threshold) <= len(self.profile_keys):
            raise ValueError("near_collision_threshold is outside the field count")
        self._hasher = _KeyedHasher(hash_key)
        if reference is not None and reference._hasher.key_id != self._hasher.key_id:
            raise ValueError("Reference calibration uses a different hash key")
        if reference is not None and reference.profile_keys != self.profile_keys:
            raise ValueError("Reference calibration uses a different field vocabulary")
        self.reference = reference
        self._state = _empty_generation_state(
            self._hasher,
            int(near_collision_threshold),
            reference._hasher.key_id if reference is not None else None,
            reference.identity_hash if reference is not None else None,
            self.profile_keys,
        )

    def update(
        self,
        parsed: ParsedProfile,
        *,
        collision: CollisionResult | None = None,
    ) -> None:
        if parsed.profile_keys != self.profile_keys:
            raise ValueError("Generated profile uses a different field vocabulary")
        self._state["profiles"] += 1
        for name, value in parsed.flags().items():
            if isinstance(value, bool):
                self._state["flags"][name] = self._state["flags"].get(name, 0) + int(value)
        if parsed.decode_valid:
            mode_hash = self._hasher.digest("generation:profile-text", parsed.text)
        else:
            mode_hash = self._hasher.tokens(
                "generation:undecodable-payload", parsed.payload_token_ids
            )
        _increment(self._state["modes"], mode_hash)

        fields = parsed.first_values()
        signature = _schema_signature(fields, self.profile_keys)
        _increment(self._state["schema_signatures"], signature)
        if self.reference is not None:
            reference_schema_valid = (
                signature in self.reference._state["schema_signatures"]
            )
            self._state["flags"]["reference_schema_valid"] += int(
                reference_schema_valid
            )
            self._state["flags"]["reference_strict_generation_valid"] += int(
                reference_schema_valid and parsed.strict_generation_valid
            )
        for field, value in fields.items():
            state = self._state["fields"][field]
            state["presence"] += 1
            state["format_valid"] += int(_format_valid(field, value))
            if self.reference is None:
                range_valid = _intrinsic_range_valid(field, value)
            else:
                range_valid = self.reference.range_valid(field, value)
            state["range_valid"] += int(range_valid)
            value_hash = self._hasher.digest(
                f"field:{field}", _distribution_value(field, value)
            )
            _increment(state["value_counts"], value_hash)
            _update_moments(state["length"], len(value))
            numeric = _numeric_value(field, value)
            if numeric is not None:
                _update_moments(state["numeric"], numeric)
            _increment(state["shape_counts"], _string_shape(value))
        for pair in self._dependency_pairs:
            _update_dependency(
                self._state["dependencies"][_dependency_name(pair)],
                pair,
                fields,
                self._hasher,
            )
        _update_semantic_consistency(self._state["semantic_consistency"], fields)
        if collision is not None:
            self._update_collision(collision)

    def _update_collision(self, collision: CollisionResult) -> None:
        expected_threshold = int(self._state["near_collision_threshold"])
        if collision.near_collision_threshold != expected_threshold:
            raise ValueError("Collision result uses a different near threshold")
        state = self._state["collision"]
        state["evaluated"] += 1
        state["exact_full"] += int(collision.exact_full_profile)
        state["near"] += int(collision.near_collision)
        state["any_identifier"] += int(bool(collision.identifier_matches))
        for field in collision.identifier_matches:
            if field not in state["identifier_fields"]:
                raise ValueError("Collision result contains an unknown identifier field")
            state["identifier_fields"][field] += 1
        _increment(
            state["maximum_overlap_histogram"],
            str(collision.maximum_exact_field_overlap),
        )

    def to_state(self) -> dict[str, Any]:
        return json.loads(json.dumps(self._state, allow_nan=False, sort_keys=True))

    @classmethod
    def merge_states(
        cls,
        states: Sequence[Mapping[str, Any]],
        *,
        hash_key: bytes | str,
        reference: ReferenceCalibration | None = None,
    ) -> "GenerationMetrics":
        if not states:
            raise ValueError("At least one generation shard is required")
        threshold = int(states[0]["near_collision_threshold"])
        result = cls(
            hash_key=hash_key,
            reference=reference,
            near_collision_threshold=threshold,
            profile_keys=states[0].get("profile_keys", PROFILE_KEYS),
        )
        for state in states:
            result._merge_state(state)
        return result

    def _merge_state(self, state: Mapping[str, Any]) -> None:
        _validate_state_profile_keys(state, self.profile_keys)
        expected = {
            "version": GENERATION_METRICS_VERSION,
            "kind": "generation_metrics",
            "profile_serialization": PROFILE_SERIALIZATION,
            "hash_key_id": self._hasher.key_id,
            "reference_key_id": self._state["reference_key_id"],
            "reference_calibration_id": self._state["reference_calibration_id"],
            "near_collision_threshold": self._state["near_collision_threshold"],
        }
        for key, value in expected.items():
            if state.get(key) != value:
                raise ValueError(f"Generation shard identity mismatch for {key}")
        self._state["profiles"] += int(state["profiles"])
        _merge_counter(self._state["flags"], state["flags"])
        _merge_counter(self._state["schema_signatures"], state["schema_signatures"])
        _merge_counter(self._state["modes"], state["modes"])
        for field in self.profile_keys:
            destination = self._state["fields"][field]
            source = state["fields"][field]
            for name in ("presence", "format_valid", "range_valid"):
                destination[name] += int(source[name])
            _merge_counter(destination["value_counts"], source["value_counts"])
            _merge_counter(destination["shape_counts"], source["shape_counts"])
            _merge_moments(destination["length"], source["length"])
            _merge_moments(destination["numeric"], source["numeric"])
        for name in self._state["dependencies"]:
            destination = self._state["dependencies"][name]
            source = state["dependencies"][name]
            destination["count"] += int(source["count"])
            for counter in ("left", "right", "joint"):
                _merge_counter(destination[counter], source[counter])
        _merge_semantic_consistency(
            self._state["semantic_consistency"], state["semantic_consistency"]
        )
        destination_collision = self._state["collision"]
        source_collision = state["collision"]
        for name in ("evaluated", "exact_full", "near", "any_identifier"):
            destination_collision[name] += int(source_collision[name])
        for field in destination_collision["identifier_fields"]:
            destination_collision["identifier_fields"][field] += int(
                source_collision["identifier_fields"][field]
            )
        _merge_counter(
            destination_collision["maximum_overlap_histogram"],
            source_collision["maximum_overlap_histogram"],
        )

    def _finalize_field(self, field: str, profiles: int) -> dict[str, Any]:
        state = self._state["fields"][field]
        presence = int(state["presence"])
        counts = state["value_counts"]
        largest_mode = max(counts.values(), default=0)
        result: dict[str, Any] = {
            "type": FIELD_TYPES.get(field, "string"),
            "presence": presence,
            "presence_rate": presence / profiles if profiles else 0.0,
            "format_valid_rate": state["format_valid"] / presence if presence else 0.0,
            "range_valid_rate": state["range_valid"] / presence if presence else 0.0,
            "unique_values": len(counts),
            "uniqueness_rate": len(counts) / presence if presence else 0.0,
            "largest_mode_frequency": largest_mode / presence if presence else 0.0,
            "entropy_nats": counter_entropy(counts),
        }
        reference_state = (
            self.reference.field_state(field) if self.reference is not None else None
        )
        if FIELD_TYPES.get(field, "string") == "categorical":
            distribution = {
                "support": len(counts),
                "effective_support": math.exp(counter_entropy(counts)),
            }
            if reference_state is not None:
                distribution.update(
                    {
                        "reference_support": len(reference_state["value_counts"]),
                        **distribution_distances(
                            counts, reference_state["value_counts"]
                        ),
                    }
                )
            result["categorical_distribution"] = distribution
        elif FIELD_TYPES.get(field, "string") == "numeric":
            numeric = _finalize_moments(state["numeric"])
            if reference_state is not None:
                reference_numeric = _finalize_moments(reference_state["numeric"])
                numeric["reference"] = reference_numeric
                numeric["exact_value_distance"] = distribution_distances(
                    counts, reference_state["value_counts"]
                )
                if numeric["mean"] is not None and reference_numeric["mean"] is not None:
                    denominator = reference_numeric["std"] or 1.0
                    numeric["standardized_mean_difference"] = (
                        numeric["mean"] - reference_numeric["mean"]
                    ) / denominator
                    numeric["std_ratio"] = (
                        numeric["std"] / reference_numeric["std"]
                        if reference_numeric["std"]
                        else None
                    )
            result["numeric_distribution"] = numeric
        else:
            string_summary: dict[str, Any] = {
                "length": _finalize_moments(state["length"]),
                "shape_support": len(state["shape_counts"]),
                "shape_entropy_nats": counter_entropy(state["shape_counts"]),
            }
            if reference_state is not None:
                string_summary["reference_length"] = _finalize_moments(
                    reference_state["length"]
                )
                string_summary["shape_distance"] = distribution_distances(
                    state["shape_counts"], reference_state["shape_counts"]
                )
                string_summary["exact_value_distance"] = distribution_distances(
                    counts, reference_state["value_counts"]
                )
            result["string_distribution"] = string_summary
        return result

    def finalize(self) -> dict[str, Any]:
        profiles = int(self._state["profiles"])
        modes = self._state["modes"]
        largest_mode = max(modes.values(), default=0)
        flags = {
            name: {
                "count": int(count),
                "rate": count / profiles if profiles else 0.0,
            }
            for name, count in sorted(self._state["flags"].items())
        }
        dependencies: dict[str, Any] = {}
        for name, state in self._state["dependencies"].items():
            summary = _dependency_statistics(state)
            summary["coverage_rate"] = summary["count"] / profiles if profiles else 0.0
            if self.reference is not None:
                reference_state = self.reference.dependency_state(name)
                summary["reference"] = _dependency_statistics(reference_state)
                summary["joint_distance"] = distribution_distances(
                    state["joint"], reference_state["joint"]
                )
            dependencies[name] = summary
        collision = self._state["collision"]
        evaluated = int(collision["evaluated"])
        semantic_consistency = _finalize_semantic_consistency(
            self._state["semantic_consistency"], profiles=profiles
        )
        if self.reference is not None:
            reference_semantic = _finalize_semantic_consistency(
                self.reference._state["semantic_consistency"],
                profiles=self.reference.profiles,
            )
            semantic_consistency["reference"] = reference_semantic
            generated_agreement = semantic_consistency["age_matches_elapsed_years"]
            reference_agreement = reference_semantic["age_matches_elapsed_years"]
            generated_ordering = semantic_consistency[
                "date_not_before_date_of_birth"
            ]
            reference_ordering = reference_semantic["date_not_before_date_of_birth"]
            semantic_consistency["rate_differences"] = {
                "date_order_consistency_absolute": abs(
                    float(generated_ordering["consistency_rate"])
                    - float(reference_ordering["consistency_rate"])
                ),
                "age_exact_absolute": abs(
                    float(generated_agreement["exact_rate"])
                    - float(reference_agreement["exact_rate"])
                ),
                "age_within_one_year_absolute": abs(
                    float(generated_agreement["within_one_year_rate"])
                    - float(reference_agreement["within_one_year_rate"])
                ),
            }
        schema_counts = self._state["schema_signatures"]
        schema: dict[str, Any] = {
            "signature_support": len(schema_counts),
            "signature_counts": dict(schema_counts),
            "signature_rates": {
                signature: count / profiles if profiles else 0.0
                for signature, count in sorted(schema_counts.items())
            },
        }
        if self.reference is not None:
            reference_profiles = self.reference.profiles
            reference_counts = self.reference._state["schema_signatures"]
            generated_signature_rates = {
                signature: count / profiles if profiles else 0.0
                for signature, count in schema_counts.items()
            }
            reference_signature_rates = {
                signature: count / reference_profiles
                if reference_profiles
                else 0.0
                for signature, count in reference_counts.items()
            }
            key_presence_absolute_differences = {}
            generated_key_presence_rates = {}
            reference_key_presence_rates = {}
            reference_key_presence_counts = {}
            for field in self.profile_keys:
                generated_rate = (
                    self._state["fields"][field]["presence"] / profiles
                    if profiles
                    else 0.0
                )
                reference_rate = (
                    self.reference._state["fields"][field]["presence"]
                    / reference_profiles
                    if reference_profiles
                    else 0.0
                )
                generated_key_presence_rates[field] = generated_rate
                reference_key_presence_rates[field] = reference_rate
                reference_key_presence_counts[field] = int(
                    self.reference._state["fields"][field]["presence"]
                )
                key_presence_absolute_differences[field] = abs(
                    generated_rate - reference_rate
                )
            signature_absolute_differences = {
                signature: abs(
                    generated_signature_rates.get(signature, 0.0)
                    - reference_signature_rates.get(signature, 0.0)
                )
                for signature in sorted(
                    set(generated_signature_rates) | set(reference_signature_rates)
                )
            }
            schema.update(
                {
                    "reference_profiles": reference_profiles,
                    "reference_signature_support": len(reference_counts),
                    "reference_signature_counts": dict(reference_counts),
                    "reference_signature_rates": {
                        signature: reference_signature_rates[signature]
                        for signature in sorted(reference_signature_rates)
                    },
                    "signature_distance": distribution_distances(
                        schema_counts, reference_counts
                    ),
                    "signature_absolute_differences": (
                        signature_absolute_differences
                    ),
                    "maximum_signature_absolute_difference": max(
                        signature_absolute_differences.values(),
                        default=0.0,
                    ),
                    "generated_key_presence_rates": generated_key_presence_rates,
                    "reference_key_presence_rates": reference_key_presence_rates,
                    "reference_key_presence_counts": reference_key_presence_counts,
                    "key_presence_absolute_differences": (
                        key_presence_absolute_differences
                    ),
                    "maximum_key_presence_absolute_difference": max(
                        key_presence_absolute_differences.values(),
                        default=0.0,
                    ),
                }
            )
        return {
            "version": GENERATION_METRICS_VERSION,
            "profile_serialization": PROFILE_SERIALIZATION,
            **_profile_schema_metadata(self.profile_keys),
            "profiles": profiles,
            "validity": flags,
            "schema": schema,
            "diversity": {
                "unique_profiles": len(modes),
                "uniqueness_rate": len(modes) / profiles if profiles else 0.0,
                "largest_mode_count": largest_mode,
                "largest_mode_frequency": largest_mode / profiles if profiles else 0.0,
                "entropy_nats": counter_entropy(modes),
            },
            "fields": {
                field: self._finalize_field(field, profiles)
                for field in self.profile_keys
            },
            "dependencies": dependencies,
            "semantic_consistency": semantic_consistency,
            "collisions": {
                "evaluated": evaluated,
                "near_collision_threshold": self._state[
                    "near_collision_threshold"
                ],
                "exact_full_profile_count": int(collision["exact_full"]),
                "exact_full_profile_rate": (
                    collision["exact_full"] / evaluated if evaluated else 0.0
                ),
                "near_collision_count": int(collision["near"]),
                "near_collision_rate": collision["near"] / evaluated if evaluated else 0.0,
                "any_identifier_match_count": int(collision["any_identifier"]),
                "any_identifier_match_rate": (
                    collision["any_identifier"] / evaluated if evaluated else 0.0
                ),
                "identifier_field_match_counts": dict(collision["identifier_fields"]),
                "maximum_exact_field_overlap_histogram": dict(
                    collision["maximum_overlap_histogram"]
                ),
                "maximum_observed_exact_field_overlap": max(
                    (int(value) for value in collision["maximum_overlap_histogram"]),
                    default=0,
                ),
            },
        }


__all__ = [
    "DEFAULT_NEAR_COLLISION_THRESHOLD",
    "DEPENDENCY_PAIRS",
    "FIELD_TYPES",
    "GENERATION_METRICS_VERSION",
    "IDENTIFIER_FIELDS",
    "CollisionIndex",
    "CollisionResult",
    "GenerationMetrics",
    "ParsedProfile",
    "ReferenceCalibration",
    "parse_eos_truncated_profile",
    "parse_profile_text",
]
