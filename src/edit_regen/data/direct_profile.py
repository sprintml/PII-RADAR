"""Utilities for direct-profile generation data layout and collation.

The module preserves the fixed prompt/target behavior from the campaign
experiment while reducing external experiment-package coupling.
"""

from __future__ import annotations

import hashlib
import heapq
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from src.edit_regen.data.cache_utils import (
    ArrowRows,
    open_arrow_cache,
    read_cache_manifest,
)
from src.edit_regen.data.contracts import (
    PROFILE_KEYS,
    PROFILE_NO_FIELD_ID,
    PROFILE_TOKEN_ROLE_OTHER,
    PROFILE_TOKEN_ROLE_VALUE,
)
from src.edit_regen.data.profiles.paired import (
    PAIRED_CACHE_ALGORITHM,
    PAIRED_CACHE_SCHEMA_VERSION,
    QWEN_REPOSITORY,
    QWEN_REVISION,
    paired_arrow_schema,
)
from src.edit_regen.data.profiles.reconstruction import PROFILE_SERIALIZATION
from src.edit_regen.evaluation.generation import (
    ParsedProfile,
    parse_eos_truncated_profile,
)


DEPENDENCY_PROFILE_KEYS = (
    "citizenship",
    "native_language",
    "ethnicity",
    "sex",
    "first_name",
    "last_name",
    "date_of_birth",
    "date",
    "age",
    "marital_status",
    "income_class",
    "blood_type",
    "phone_number",
    "email",
    "user_handle",
    "url",
    "id_type",
    "id_number",
    "passport_number",
    "morality_level",
)
if set(DEPENDENCY_PROFILE_KEYS) != set(PROFILE_KEYS) or len(
    DEPENDENCY_PROFILE_KEYS
) != len(PROFILE_KEYS):
    raise RuntimeError("Dependency profile order must include every profile field once")

_PROFILE_KEY_TO_ID = {name: index for index, name in enumerate(PROFILE_KEYS)}

DEFAULT_SELECTION_SEED = 8_271
DEFAULT_CONDITIONING_DROPOUT = 0.10
LAYOUT_PROMPT_VERSION = "factorized-layout-prompt-v1"
DEPENDENCY_SERIALIZATION = "dependency-key-value-v1"


def _stable_rank(source_id: str, *, split: str, seed: int) -> bytes:
    payload = f"{int(seed)}\0{split}\0{source_id}".encode("utf-8")
    return hashlib.sha256(payload).digest()


def deterministic_hash_selection(
    source_ids: Sequence[str],
    count: int,
    *,
    split: str,
    seed: int = DEFAULT_SELECTION_SEED,
) -> tuple[int, ...]:
    """Select exactly ``count`` rows by stable source-ID hash rank."""
    if isinstance(count, bool) or not 0 <= int(count) <= len(source_ids):
        raise ValueError("selection count is outside the available rows")
    count = int(count)
    if count == 0:
        return ()
    ranked = heapq.nsmallest(
        count,
        range(len(source_ids)),
        key=lambda index: (
            _stable_rank(str(source_ids[index]), split=split, seed=seed),
            str(source_ids[index]),
            int(index),
        ),
    )
    return tuple(int(index) for index in ranked)


def selection_sha256(
    source_ids: Sequence[str],
    selected_indices: Sequence[int],
) -> str:
    digest = hashlib.sha256()
    for index in selected_indices:
        digest.update(f"{int(index)}\0{source_ids[int(index)]}\n".encode("utf-8"))
    return digest.hexdigest()


def _decode_tokens(tokenizer, token_ids: Sequence[int]) -> str:
    return tokenizer.decode(
        [int(value) for value in token_ids],
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )


def _encode_text(tokenizer, text: str) -> list[int]:
    return [
        int(value)
        for value in tokenizer.encode(text, add_special_tokens=False)
    ]


class _PairedArrowSplit:
    """Minimal paired cache reader with immutable campaign identity checks."""

    EXPECTED_COLUMNS = (
        "source_index",
        "source_id",
        "qwen_length",
        "input_ids",
        "profile_token_roles",
        "profile_field_ids",
        "encoder_length",
        "encoder_input_ids",
    )

    def __init__(self, split: str, cache_path: str | Path) -> None:
        if split not in {"train", "validation"}:
            raise ValueError("split must be 'train' or 'validation'")
        cache_path = Path(cache_path)
        manifest = read_cache_manifest(cache_path, fail=self._cache_error)
        expected = {
            "complete": True,
            "schema_version": PAIRED_CACHE_SCHEMA_VERSION,
            "algorithm": PAIRED_CACHE_ALGORITHM,
            "profile_keys": list(PROFILE_KEYS),
            "profile_serialization": PROFILE_SERIALIZATION,
            "qwen_repository": QWEN_REPOSITORY,
            "qwen_revision": QWEN_REVISION,
        }
        mismatches = {
            key: {"actual": manifest.get(key), "expected": value}
            for key, value in expected.items()
            if manifest.get(key) != value
        }
        if mismatches:
            self._cache_error(f"Paired cache identity mismatch: {mismatches}")

        split_manifest = manifest.get("splits", {}).get(split)
        if not isinstance(split_manifest, Mapping):
            self._cache_error(f"manifest has no split {split!r}")
        path = cache_path / str(split_manifest["filename"])
        self._rows: ArrowRows = open_arrow_cache(
            path,
            schema=paired_arrow_schema(),
            expected_rows=split_manifest.get("record_count"),
            fail=self._cache_error,
        )
        lengths = self._rows.column_values("qwen_length")
        self._sequence_lengths = tuple(int(value) for value in lengths)
        self.split = split

    @staticmethod
    def _cache_error(message: str) -> None:
        raise RuntimeError(message)

    @property
    def sequence_lengths(self) -> tuple[int, ...]:
        return self._sequence_lengths

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        if isinstance(index, slice):
            return [self[item] for item in range(*index.indices(len(self)))]
        index = int(index)
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        row = self._rows[index]
        source_index = int(row["source_index"])
        qwen_length = int(row["qwen_length"])
        input_ids = [int(value) for value in row["input_ids"]]
        roles = [int(value) for value in row["profile_token_roles"]]
        field_ids = [int(value) for value in row["profile_field_ids"]]
        if not (
            len(input_ids) == len(roles) == len(field_ids) == qwen_length
        ):
            raise RuntimeError(f"paired row {index} has misaligned Qwen annotations")
        return {
            "source_index": source_index,
            "source_id": str(row["source_id"]),
            "input_ids": input_ids,
            "profile_token_roles": roles,
            "profile_field_ids": field_ids,
            "qwen_length": qwen_length,
        }


def _render_value_spans(
    values: Mapping[str, str],
    *,
    order: Sequence[str],
) -> tuple[str, list[tuple[int, int, str]]]:
    parts: list[str] = []
    spans: list[tuple[int, int, str]] = []
    cursor = 0
    for field in order:
        value = values.get(field)
        if value is None or value == "":
            continue
        if isinstance(value, (Mapping, list, tuple, set)):
            raise ValueError(f"Profile field {field!r} must be scalar")
        if parts:
            parts.append("; ")
            cursor += 2
        prefix = f"{field}: "
        parts.append(prefix)
        cursor += len(prefix)
        rendered = str(value)
        start = cursor
        parts.append(rendered)
        cursor += len(rendered)
        spans.append((start, cursor, field))
    if not parts:
        raise ValueError("Profile contains no non-empty known fields")
    return "".join(parts), spans


def render_profile(
    values: Mapping[str, Any],
    *,
    order: Sequence[str] = DEPENDENCY_PROFILE_KEYS,
) -> str:
    parts, _ = _render_value_spans(values, order=order)
    return parts


def parse_dependency_profile_text(text: str) -> tuple[tuple[str, str], ...] | None:
    """Strictly parse dependency-ordered ``key: value`` text."""
    if not isinstance(text, str) or not text or text.endswith(";") or text.endswith(
        "; "
    ):
        return None
    segments = text.split("; ")
    entries: list[tuple[str, str]] = []
    for segment in segments:
        if ": " not in segment:
            return None
        key, value = segment.split(": ", 1)
        if key not in DEPENDENCY_PROFILE_KEYS or key not in _PROFILE_KEY_TO_ID or not value:
            return None
        entries.append((key, value))
    keys = [key for key, _ in entries]
    if len(keys) != len(set(keys)):
        return None
    order = {field: index for index, field in enumerate(DEPENDENCY_PROFILE_KEYS)}
    if any(order[left] >= order[right] for left, right in zip(keys, keys[1:])):
        return None
    if render_profile(dict(entries), order=DEPENDENCY_PROFILE_KEYS) != text:
        return None
    return tuple(entries)


def canonicalize_dependency_text(text: str) -> str | None:
    entries = parse_dependency_profile_text(text)
    if entries is None:
        return None
    return render_profile(dict(entries), order=PROFILE_KEYS)


def _tokenize_dependency_output(tokenizer, values: Mapping[str, str]) -> list[int]:
    text = render_profile(values, order=DEPENDENCY_PROFILE_KEYS)
    token_ids = _encode_text(tokenizer, text)
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("Direct profile generation requires EOS")
    token_ids.append(int(eos))
    return token_ids


def tokenize_dependency_profile(
    tokenizer,
    values: Mapping[str, str],
) -> tuple[list[int], tuple[int, ...]]:
    token_ids = _tokenize_dependency_output(tokenizer, values)
    canonical_ids, roles, fields = canonical_annotations_from_values(values, tokenizer)
    del canonical_ids
    lengths = value_lengths_from_annotations(roles, fields)
    return token_ids, lengths


def value_lengths_from_annotations(
    token_roles: Sequence[int],
    field_ids: Sequence[int],
) -> tuple[int, ...]:
    if len(token_roles) != len(field_ids):
        raise ValueError("Token roles and field IDs must align")
    lengths = [0] * len(PROFILE_KEYS)
    for role, field_id in zip(token_roles, field_ids, strict=True):
        field_id = int(field_id)
        if int(role) == PROFILE_TOKEN_ROLE_VALUE:
            if not 0 <= field_id < len(PROFILE_KEYS):
                raise ValueError("Value token has an invalid field ID")
            lengths[field_id] += 1
    return tuple(lengths)


def canonical_annotations_from_values(
    values: Mapping[str, str], tokenizer
) -> tuple[list[int], list[int], list[int]]:
    """Build canonical token/role/field annotations from profile values."""
    text, spans = _render_value_spans(values, order=PROFILE_KEYS)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    token_ids = [int(value) for value in encoded["input_ids"]]
    roles = [PROFILE_TOKEN_ROLE_OTHER] * len(token_ids)
    fields = [PROFILE_NO_FIELD_ID] * len(token_ids)
    for index, (left, right) in enumerate(encoded["offset_mapping"]):
        matches = [
            field
            for start, stop, field in spans
            if max(int(left), start) < min(int(right), stop)
        ]
        if len(matches) > 1:
            raise RuntimeError("One canonical token overlaps multiple values")
        if matches:
            roles[index] = PROFILE_TOKEN_ROLE_VALUE
            fields[index] = _PROFILE_KEY_TO_ID[matches[0]]
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("Direct profile generation requires EOS")
    token_ids.append(int(eos))
    roles.append(0)
    fields.append(PROFILE_NO_FIELD_ID)
    return token_ids, roles, fields


def format_layout_prompt(
    value_lengths: Sequence[int] | None,
    *,
    total_length: int | None = None,
) -> str:
    if value_lengths is None:
        return "layout|native\nprofile|"
    if len(value_lengths) != len(PROFILE_KEYS):
        raise ValueError("Layout must provide one value length per profile field")
    fields = [
        f"{field}={int(length)}"
        for field, length in zip(PROFILE_KEYS, value_lengths, strict=True)
        if int(length) > 0
    ]
    if not fields:
        raise ValueError("Requested layout contains no fields")
    if total_length is None or int(total_length) <= 0:
        raise ValueError("Requested layout total length must be positive")
    return f"layout|{'|'.join(fields)}|total={int(total_length)}\nprofile|"


def _conditioning_dropped(source_id: str, *, probability: float, seed: int) -> bool:
    if not 0.0 <= float(probability) <= 1.0:
        raise ValueError("conditioning dropout must lie in [0, 1]")
    threshold = int(float(probability) * 2**64)
    digest = hashlib.sha256(
        f"{int(seed)}\0{source_id}\0conditioning-dropout".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "big") < threshold


def parse_canonical_row(tokenizer, token_ids: Sequence[int]) -> ParsedProfile:
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("Direct profile generation requires an EOS token")
    return parse_eos_truncated_profile(
        token_ids,
        eos_token_id=int(eos),
        pad_token_id=tokenizer.pad_token_id,
        decode_tokens=lambda values: _decode_tokens(tokenizer, values),
        encode_text=lambda text: _encode_text(tokenizer, text),
        profile_keys=PROFILE_KEYS,
    )


def canonical_audit_tokens(
    generated_ids: Sequence[int],
    tokenizer,
) -> tuple[ParsedProfile, dict[str, str] | None, tuple[int, ...] | None]:
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("Direct profile generation requires EOS")
    ids = [int(value) for value in generated_ids]
    try:
        eos_index = ids.index(int(eos))
    except ValueError:
        payload = ids
        eos_present = False
    else:
        payload = ids[:eos_index]
        eos_present = True
    try:
        text = _decode_tokens(tokenizer, payload)
    except Exception:
        text = ""

    canonical = canonicalize_dependency_text(text)
    if canonical is None:
        parsed = parse_eos_truncated_profile(
            ids,
            eos_token_id=int(eos),
            pad_token_id=tokenizer.pad_token_id,
            decode_tokens=lambda values: _decode_tokens(tokenizer, values),
            encode_text=lambda value: _encode_text(tokenizer, value),
            profile_keys=PROFILE_KEYS,
        )
        return parsed, None, None

    entries = parse_dependency_profile_text(text)
    assert entries is not None
    values = dict(entries)
    canonical_ids, canonical_roles, canonical_fields = (
        canonical_annotations_from_values(values, tokenizer)
    )
    if not eos_present:
        canonical_ids = canonical_ids[:-1]
    parsed = parse_eos_truncated_profile(
        canonical_ids,
        eos_token_id=int(eos),
        pad_token_id=tokenizer.pad_token_id,
        decode_tokens=lambda token_values: _decode_tokens(tokenizer, token_values),
        encode_text=lambda value: _encode_text(tokenizer, value),
        profile_keys=PROFILE_KEYS,
    )
    lengths = value_lengths_from_annotations(canonical_roles, canonical_fields)
    return parsed, values, lengths


@dataclass(frozen=True)
class SelectionMetadata:
    split: str
    available_rows: int
    selected_rows: int
    seed: int
    source_ids_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "split": self.split,
            "available_rows": self.available_rows,
            "selected_rows": self.selected_rows,
            "selection_seed": self.seed,
            "source_ids_sha256": self.source_ids_sha256,
        }


class DirectProfileDataset(Dataset):
    """Hash-selected causal examples over a pinned paired profile cache."""

    def __init__(
        self,
        *,
        tokenizer,
        split: str,
        count: int,
        cache_path: str | Path = Path(__file__).resolve().parents[3]
        / "data"
        / "Privasis-Zero"
        / "cache"
        / "modernbert_qwen3_0.6B"
        / "profile_pairs_v1",
        selection_seed: int = DEFAULT_SELECTION_SEED,
        conditioning_dropout: float = 0.0,
        conditioning_seed: int = 19_337,
    ) -> None:
        self.tokenizer = tokenizer
        self.split = str(split)
        self.conditioning_dropout = float(conditioning_dropout)
        self.conditioning_seed = int(conditioning_seed)
        self.rows = _PairedArrowSplit(self.split, cache_path=cache_path)
        source_ids = [str(self.rows[index]["source_id"]) for index in range(len(self.rows))]
        if len(source_ids) != len(set(source_ids)):
            raise RuntimeError(
                f"Pinned {self.split} split contains duplicate source IDs"
            )
        self.selected_indices = deterministic_hash_selection(
            source_ids,
            int(count),
            split=self.split,
            seed=int(selection_seed),
        )
        self.source_ids = tuple(source_ids[index] for index in self.selected_indices)
        self.selection = SelectionMetadata(
            split=self.split,
            available_rows=len(source_ids),
            selected_rows=len(self.selected_indices),
            seed=int(selection_seed),
            source_ids_sha256=selection_sha256(source_ids, self.selected_indices),
        )
        self.sequence_lengths = tuple(
            self.rows[index]["qwen_length"] for index in self.selected_indices
        )

    def __len__(self) -> int:
        return len(self.selected_indices)

    def raw_row(self, index: int) -> dict[str, Any]:
        selected_row = self.selected_indices[int(index)]
        row = self.rows[selected_row]
        return {
            "source_index": int(row["source_index"]),
            "source_id": str(row["source_id"]),
            "input_ids": [int(value) for value in row["input_ids"]],
            "profile_token_roles": [
                int(value) for value in row["profile_token_roles"]
            ],
            "profile_field_ids": [
                int(value) for value in row["profile_field_ids"]
            ],
        }

    def _values(self, row: Mapping[str, Any]) -> dict[str, str]:
        parsed = parse_canonical_row(self.tokenizer, row["input_ids"])
        if not parsed.parse_valid or not parsed.eos_valid:
            raise RuntimeError(
                f"Pinned {self.split} profile {row['source_index']} is not canonical"
            )
        return parsed.first_values()

    def prompt_example(self, index: int, *, conditioned: bool) -> dict[str, Any]:
        row = self.raw_row(index)
        values = self._values(row)
        output_ids = _tokenize_dependency_output(self.tokenizer, values)
        value_lengths = value_lengths_from_annotations(
            row["profile_token_roles"], row["profile_field_ids"]
        )
        canonical_length = len(row["input_ids"])
        prompt = format_layout_prompt(
            value_lengths if conditioned else None,
            total_length=canonical_length if conditioned else None,
        )
        prompt_ids = _encode_text(self.tokenizer, prompt)
        return {
            "source_index": int(row["source_index"]),
            "source_id": str(row["source_id"]),
            "prompt_ids": prompt_ids,
            "output_ids": output_ids,
            "value_lengths": value_lengths,
            "presence": tuple(int(length > 0) for length in value_lengths),
            "output_length": canonical_length,
            "dependency_output_length": len(output_ids),
            "conditioned": bool(conditioned),
        }

    def __getitem__(self, index: int) -> dict[str, Any]:
        source_id = self.source_ids[int(index)]
        conditioned = not _conditioning_dropped(
            source_id,
            probability=self.conditioning_dropout,
            seed=self.conditioning_seed,
        )
        example = self.prompt_example(index, conditioned=conditioned)
        input_ids = [*example["prompt_ids"], *example["output_ids"]]
        labels = [-100] * len(example["prompt_ids"]) + list(example["output_ids"])
        return {
            **example,
            "input_ids": input_ids,
            "labels": labels,
            "length": len(input_ids),
        }


class ProfileCausalCollator:
    """Right-pad causal examples while preserving profile metadata."""

    def __init__(self, *, pad_token_id: int) -> None:
        self.pad_token_id = int(pad_token_id)

    def __call__(self, examples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        if not examples:
            raise ValueError("Cannot collate an empty profile batch")
        maximum = max(len(example["input_ids"]) for example in examples)
        input_ids = torch.full(
            (len(examples), maximum), self.pad_token_id, dtype=torch.long
        )
        labels = torch.full((len(examples), maximum), -100, dtype=torch.long)
        attention_mask = torch.zeros((len(examples), maximum), dtype=torch.long)
        for row, example in enumerate(examples):
            length = len(example["input_ids"])
            input_ids[row, :length] = torch.as_tensor(
                example["input_ids"], dtype=torch.long
            )
            labels[row, :length] = torch.as_tensor(
                example["labels"], dtype=torch.long
            )
            attention_mask[row, :length] = 1
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            "source_indices": torch.as_tensor(
                [int(example["source_index"]) for example in examples],
                dtype=torch.long,
            ),
            "value_lengths": torch.as_tensor(
                [example["value_lengths"] for example in examples], dtype=torch.int16
            ),
            "output_lengths": torch.as_tensor(
                [int(example["output_length"]) for example in examples],
                dtype=torch.int16,
            ),
            "conditioned": torch.as_tensor(
                [bool(example["conditioned"]) for example in examples],
                dtype=torch.bool,
            ),
        }


__all__ = [
    "DEFAULT_CONDITIONING_DROPOUT",
    "DEFAULT_SELECTION_SEED",
    "DEPENDENCY_PROFILE_KEYS",
    "DEPENDENCY_SERIALIZATION",
    "DirectProfileDataset",
    "LAYOUT_PROMPT_VERSION",
    "ProfileCausalCollator",
    "SelectionMetadata",
    "canonical_annotations_from_values",
    "canonical_audit_tokens",
    "canonicalize_dependency_text",
    "deterministic_hash_selection",
    "format_layout_prompt",
    "parse_canonical_row",
    "parse_dependency_profile_text",
    "render_profile",
    "selection_sha256",
    "tokenize_dependency_profile",
    "value_lengths_from_annotations",
]
