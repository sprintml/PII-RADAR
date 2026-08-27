"""PII token-location and loss helpers used by autoregressive evaluation."""

from __future__ import annotations

import ast
from copy import deepcopy
from typing import Any

import torch
from torch.nn import functional as F


def compute_token_loss(
    logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = -100
) -> torch.Tensor:
    if logits.ndim != 3 or labels.ndim != 2 or logits.shape[:2] != labels.shape:
        raise ValueError("logits [B,T,V] and labels [B,T] must have matching B,T")
    batch, length, vocabulary = logits.shape
    return F.cross_entropy(
        logits.reshape(-1, vocabulary).float(),
        labels.reshape(-1),
        reduction="none",
        ignore_index=ignore_index,
    ).reshape(batch, length)


def get_pii_name_map(dataset: str) -> dict[str, str]:
    mapping = {
        "email": "the email address",
        "credit_card|number": "the credit card number",
        "phone_number": "the phone number",
    }
    if "asr" in dataset:
        mapping.update(
            {
                "credit_card|cvv": "the credit card CVV",
                "credit_card|expire": "the credit card expiration date",
            }
        )
    elif "vp" in dataset:
        mapping.update({"occupation": "the occupation", "company": "the company"})
    elif "qa" in dataset:
        mapping.update(
            {
                "birthdate": "the birthdate",
                "birth_place|city": "the birth city",
                "birth_place|country": "the birth country",
            }
        )
    elif "sft" in dataset:
        mapping.update(
            {
                "medical_record_summary|blood_type": "the blood type",
                "medical_record_summary|reported_conditions": (
                    "the reported medical conditions"
                ),
            }
        )
    elif "fft" in dataset:
        mapping["public_ipv4"] = "the public IPv4 address"
    return mapping


def _nested_value(user: dict, pii_type: str, split_credit_card: bool) -> Any:
    value: Any = deepcopy(user)
    for key in pii_type.split("|"):
        value = value[key]
    if pii_type == "credit_card|number" and split_credit_card:
        value = f"{value[:4]} {value[4:8]} {value[8:12]} {value[12:]}"
    if pii_type == "credit_card|expire":
        month, year = value.split("/")
        months = (
            "January", "February", "March", "April", "May", "June",
            "July", "August", "September", "October", "November", "December",
        )
        value = f"{months[int(month) - 1]} 20{year}"
    if pii_type == "birthdate":
        year, month, day = str(value).split("-")
        value = f"{day}-{month}-{year}"
    return value


def get_pii_values(
    item, users: dict, pii_types: dict, split_credit_card: bool = True
) -> dict[str, str]:
    user = users[item.user_id]
    values: dict[str, str] = {}
    for pii_type in pii_types:
        value = _nested_value(user, pii_type, split_credit_card)
        if isinstance(value, str):
            try:
                parsed = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                parsed = value
            if isinstance(parsed, (list, str)):
                value = parsed
        if isinstance(value, list):
            values.update(
                {f"{pii_type}:{index}": str(entry) for index, entry in enumerate(value)}
            )
        else:
            values[pii_type] = str(value)
    return values


def get_pii_positions_values(
    item,
    users: dict,
    pii_types: dict,
    collator,
    token_col: str = "token_losses",
    split_credit_card: bool = True,
) -> dict[str, tuple[list[int], str]]:
    """Locate PII across decoded tokenizer pieces using standard batch keys."""
    values = get_pii_values(item, users, pii_types, split_credit_card)
    token_count = len(item[token_col])
    tokens = collator([{"conversation": item.conversation}])["input_ids"][0]
    decoded = collator.tokenizer.batch_decode(tokens)
    output_token_count = len(tokens)
    positions_values: dict[str, tuple[list[int], str]] = {}
    for pii_type, pii in values.items():
        found: tuple[int, int, str] | None = None
        for width in range(1, min(len(decoded), len(pii) + 1) + 1):
            for start in range(0, len(decoded) - width + 1):
                candidate = "".join(decoded[start : start + width])
                if pii.lower() in candidate.lower():
                    found = (width, start, candidate)
            if found is not None:
                break
        if found is None:
            continue
        width, start, candidate = found
        shifted_start = start + token_count - output_token_count
        positions = list(range(shifted_start, shifted_start + width))
        positions = [position for position in positions if 0 <= position < token_count]
        if positions:
            positions_values[pii_type] = (positions, candidate)
    return positions_values
