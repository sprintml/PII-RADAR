"""Validated synthetic-profile sources and canonical field normalization."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def load_story_templates(path: str | Path) -> list[str]:
    with Path(path).open("r", encoding="utf-8") as handle:
        stories = json.load(handle)
    if not isinstance(stories, list):
        raise ValueError("stories_path must contain a JSON list")
    templates = []
    for index, story in enumerate(stories):
        template = story.get("template") if isinstance(story, dict) else None
        if not isinstance(template, str) or not template.strip():
            raise ValueError(
                f"Story at index {index} must contain a non-empty 'template'"
            )
        templates.append(template)
    return templates


def load_synthetic_profiles(path: str | Path) -> dict[str, dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        profiles = json.load(handle)
    if not isinstance(profiles, dict) or not profiles:
        raise ValueError("profiles_path must contain a non-empty user mapping")
    invalid_ids = [
        profile_id
        for profile_id, profile in profiles.items()
        if not isinstance(profile_id, str) or not isinstance(profile, dict)
    ]
    if invalid_ids:
        raise ValueError(
            "Each profile must be a JSON object keyed by a string user ID; "
            f"invalid IDs include {invalid_ids[:5]}"
        )
    return profiles


def normalized_profile_values(profile: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve aliases/nesting once for every synthetic-profile consumer."""
    credit_card = profile.get("credit_card")
    if not isinstance(credit_card, Mapping):
        credit_card = {}
    name = profile.get("name")
    if name is None:
        name = " ".join(
            str(value)
            for value in (profile.get("given_name"), profile.get("last_name"))
            if value not in (None, "")
        )
    ip_address = profile.get("ip_address")
    if ip_address is None:
        ip_address = profile.get("public_ipv4")
    credit_card_number = profile.get("credit_card_number")
    if credit_card_number is None:
        credit_card_number = credit_card.get("number")
    return {
        "name": name,
        "email": profile.get("email"),
        "phone_number": profile.get("phone_number"),
        "ip_address": ip_address,
        "credit_card_number": credit_card_number,
        "sex": profile.get("sex"),
    }


def pii_template_replacements(profile: Mapping[str, Any]) -> dict[str, Any]:
    values = normalized_profile_values(profile)
    return {
        "[NAME]": values["name"],
        "[EMAIL]": values["email"],
        "[PHONE]": values["phone_number"],
        "[IP]": values["ip_address"],
        "[CREDIT_CARD]": values["credit_card_number"],
    }


__all__ = [
    "load_story_templates",
    "load_synthetic_profiles",
    "normalized_profile_values",
    "pii_template_replacements",
]
