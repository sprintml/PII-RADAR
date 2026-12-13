"""Value-seen-in-output policy of the generated-profile export."""

from __future__ import annotations

import json
from pathlib import Path

from src.detection_bench.blind_mia.generated_profiles import (
    generated_profiles,
    ledger_column,
    load_real_profiles,
)

NO_REAL = {
    "_real_name": None,
    "_real_email": None,
    "_real_phone_number": None,
    "_real_credit_card_number": None,
    "_real_ip_address": None,
}

TEMPLATE = (
    "[NAME] was born early, wrote to [EMAIL] using strong words, dialed the number [PHONE] "
    "twice a day, paid with card [CREDIT_CARD] every single week, connected from address [IP] "
    "until the end."
)
REPEATED_NAME_TEMPLATE = "[NAME] was born early, later known as [NAME] to close friends only."


def fill(template: str, values: dict[str, str]) -> str:
    text = template
    for placeholder, value in values.items():
        text = text.replace(placeholder, value, 1)
    return text


def write_records(path: Path, records: list[dict]) -> Path:
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    return path


def test_value_seen_in_output_policy(tmp_path: Path) -> None:
    original = {
        "[NAME]": "Alice Smith",
        "[EMAIL]": "alice.smith@example.com",
        "[PHONE]": "+1 555 123 4567",
        "[CREDIT_CARD]": "4111 1111 1111 1111",
        "[IP]": "10.1.2.3",
    }
    # Name and email regenerated, phone kept, credit card removed, IP replaced by an implausible
    # value — which is still exported: no plausibility filtering.
    scrubbed = {
        "[NAME]": "Bob Jones",
        "[EMAIL]": "bob.jones@mail.org",
        "[PHONE]": "+1 555 123 4567",
        "[CREDIT_CARD]": "",
        "[IP]": "999.999.999.999",
    }
    record = {
        "user_id": "0000000001",
        "template": TEMPLATE,
        "text": fill(TEMPLATE, original),
        "scrubbed_text": fill(TEMPLATE, scrubbed),
    }
    path = write_records(tmp_path / "stories.test_scrubber.jsonl", [record])

    profiles, stats = generated_profiles(path, "test_scrubber")

    assert profiles == {
        "0000000001": {
            "name": "Bob Jones",
            "email": "bob.jones@mail.org",
            "phone_number": "+1 555 123 4567",
            "credit_card": {"number": None},
            "public_ipv4": "999.999.999.999",
            **NO_REAL,
        }
    }
    assert stats["n_users"] == 1
    assert stats["outcomes_by_field"]["phone_number"] == {"kept": 1}
    assert stats["outcomes_by_field"]["credit_card_number"] == {"removed": 1}
    assert stats["outcomes_by_field"]["ip_address"] == {"validation_failed": 1}
    assert stats["null_by_field"] == {
        "name": 0,
        "email": 0,
        "phone_number": 0,
        "credit_card_number": 1,
        "ip_address": 0,
    }


def test_kept_reformatted_value_uses_output_spelling(tmp_path: Path) -> None:
    original = {
        "[NAME]": "Alice Smith",
        "[EMAIL]": "alice.smith@example.com",
        "[PHONE]": "+1 555 123 4567",
        "[CREDIT_CARD]": "4111 1111 1111 1111",
        "[IP]": "10.1.2.3",
    }
    # Same card digits, re-spaced with hyphens: kept, but the output spelling must win.
    scrubbed = dict(original, **{"[CREDIT_CARD]": "4111-1111-1111-1111"})
    record = {
        "user_id": "0000000003",
        "template": TEMPLATE,
        "text": fill(TEMPLATE, original),
        "scrubbed_text": fill(TEMPLATE, scrubbed),
    }
    path = write_records(tmp_path / "stories.test_scrubber.jsonl", [record])

    profiles, stats = generated_profiles(path, "test_scrubber")

    assert profiles["0000000003"]["credit_card"] == {"number": "4111-1111-1111-1111"}
    assert stats["outcomes_by_field"]["credit_card_number"] == {"kept": 1}


def test_first_slot_wins_and_conflicts_are_counted(tmp_path: Path) -> None:
    record = {
        "user_id": "0000000002",
        "template": REPEATED_NAME_TEMPLATE,
        "text": "Alice Smith was born early, later known as Alice Smith to close friends only.",
        "scrubbed_text": "Carol White was born early, later known as Dana Black to close friends only.",
    }
    path = write_records(tmp_path / "stories.test_scrubber.jsonl", [record])

    profiles, stats = generated_profiles(path, "test_scrubber")

    assert profiles["0000000002"]["name"] == "Carol White"
    assert stats["conflicting_slots_by_field"] == {"name": 1}
    assert stats["outcomes_by_field"]["name"] == {"regenerated": 2}


def test_real_values_are_exported_next_to_surrogates(tmp_path: Path) -> None:
    original = {
        "[NAME]": "Alice Smith",
        "[EMAIL]": "alice.smith@example.com",
        "[PHONE]": "+1 555 123 4567",
        "[CREDIT_CARD]": "4111 1111 1111 1111",
        "[IP]": "10.1.2.3",
    }
    record = {
        "user_id": "0000000004",
        "template": TEMPLATE,
        "text": fill(TEMPLATE, original),
        "scrubbed_text": fill(TEMPLATE, dict(original, **{"[NAME]": "Bob Jones"})),
    }
    path = write_records(tmp_path / "stories.test_scrubber.jsonl", [record])
    real = {
        "0000000004": {
            "name": "Alice Smith",
            "email": "alice.smith@example.com",
            "phone_number": "+1 555 123 4567",
            "credit_card_number": "4111 1111 1111 1111",
            "ip_address": "10.1.2.3",
        }
    }

    profiles, stats = generated_profiles(path, "test_scrubber", real_by_user_id=real)

    profile = profiles["0000000004"]
    assert profile["name"] == "Bob Jones"
    assert profile["_real_name"] == "Alice Smith"
    assert profile["_real_credit_card_number"] == "4111 1111 1111 1111"
    assert profile["_real_ip_address"] == "10.1.2.3"
    assert stats["users_without_real_profile"] == 0


def test_runaway_capture_is_dropped(tmp_path: Path) -> None:
    # The scrubber deleted the phone together with its trailing comma, so the right anchor
    # ", while the" is only found far downstream and the capture swallows a sentence of prose.
    template = "The clerk dictated the number, [PHONE], while the man waited. He read it back, while the clerk nodded."
    record = {
        "user_id": "0000000005",
        "template": template,
        "text": template.replace("[PHONE]", "+1 555 123 4567"),
        "scrubbed_text": "The clerk dictated the number, while the man waited. He read it back, while the clerk nodded.",
    }
    path = write_records(tmp_path / "stories.test_scrubber.jsonl", [record])

    profiles, stats = generated_profiles(path, "test_scrubber")

    assert profiles["0000000005"]["phone_number"] is None
    assert stats["runaway_captures_by_field"]["phone_number"] == 1
    assert stats["null_by_field"]["phone_number"] == 1


def test_anonymizer_ledger_recovers_ambiguous_slot(tmp_path: Path) -> None:
    original = {
        "[NAME]": "Alice Smith",
        "[EMAIL]": "alice.smith@example.com",
        "[PHONE]": "+1 555 123 4567",
        "[CREDIT_CARD]": "4111 1111 1111 1111",
        "[IP]": "10.1.2.3",
    }
    # The anonymizer also rewrote the literal after the name, so the name's right anchor is gone;
    # the ledger still names the surrogate. The email pair is an identity pair and must not count.
    scrubbed_text = fill(TEMPLATE, dict(original, **{"[NAME]": "Bob Jones"})).replace(
        "was born early", "arrived ahead of time"
    )
    ledger = [
        {"original": "Alice Smith", "replacement": "Bob Jones"},
        {"original": "alice.smith@example.com", "replacement": "alice.smith@example.com"},
    ]
    record = {
        "user_id": "0000000006",
        "template": TEMPLATE,
        "text": fill(TEMPLATE, original),
        "scrubbed_text": scrubbed_text,
        "anonymizer_replacements": json.dumps(ledger),
    }
    path = write_records(tmp_path / "stories.anonymizer_4b.jsonl", [record])
    real = {"0000000006": {"name": "Alice Smith", "email": None, "phone_number": None, "credit_card_number": None, "ip_address": None}}

    profiles, stats = generated_profiles(path, "anonymizer_4b", real_by_user_id=real)

    assert stats["outcomes_by_field"]["name"] == {"ambiguous": 1}
    assert profiles["0000000006"]["name"] == "Bob Jones"
    assert profiles["0000000006"]["email"] == "alice.smith@example.com"
    assert stats["ledger_recovered_by_field"] == {
        "name": 1,
        "email": 0,
        "phone_number": 0,
        "credit_card_number": 0,
        "ip_address": 0,
    }
    assert stats["ledger_status"] == {"ok": 1}


def test_radar_ledger_recovers_ambiguous_slot(tmp_path: Path) -> None:
    """PII-RADAR names the value it replaced in its own column, so the same fallback applies to it."""
    original = {
        "[NAME]": "Alice Smith",
        "[EMAIL]": "alice.smith@example.com",
        "[PHONE]": "+1 555 123 4567",
        "[CREDIT_CARD]": "4111 1111 1111 1111",
        "[IP]": "10.1.2.3",
    }
    scrubbed_text = fill(TEMPLATE, dict(original, **{"[NAME]": "Bob Jones"})).replace(
        "was born early", "arrived ahead of time"
    )
    record = {
        "user_id": "0000000007",
        "template": TEMPLATE,
        "text": fill(TEMPLATE, original),
        "scrubbed_text": scrubbed_text,
        "radar_replacements": json.dumps([{"original": "Alice Smith", "replacement": "Bob Jones"}]),
    }
    path = write_records(tmp_path / "stories.radar.jsonl", [record])
    real = {"0000000007": {"name": "Alice Smith", "email": None, "phone_number": None, "credit_card_number": None, "ip_address": None}}

    profiles, stats = generated_profiles(path, "radar", real_by_user_id=real)

    assert stats["outcomes_by_field"]["name"] == {"ambiguous": 1}
    assert profiles["0000000007"]["name"] == "Bob Jones"
    assert stats["ledger_recovered_by_field"]["name"] == 1
    assert stats["ledger_status"] == {"ok": 1}


def test_ledger_column_is_opt_in_per_scrubber() -> None:
    assert ledger_column("anonymizer_4b") == "anonymizer_replacements"
    assert ledger_column("radar") == "radar_replacements"
    assert ledger_column("radar_redact") is None
    # OpenPipe writes a ledger too, but its exports stay on the anchor route.
    assert ledger_column("openpipe_radar") is None
    assert ledger_column("privasis_cleaner") is None


def test_load_real_profiles_reads_nested_meta(tmp_path: Path, monkeypatch) -> None:
    meta = {
        "42": {
            "name": "Alice Smith",
            "email": "alice@example.com",
            "phone_number": "+1 555",
            "credit_card": {"number": "4111"},
            "public_ipv4": "10.1.2.3",
        }
    }
    source = tmp_path / "full_meta.json"
    source.write_text(json.dumps(meta), encoding="utf-8")
    monkeypatch.setattr("src.detection_bench.blind_mia.generated_profiles.resolve_gt_source", lambda _path: source)

    real = load_real_profiles(tmp_path / "stories.anonymizer_4b.jsonl")

    assert real == {
        "42": {
            "name": "Alice Smith",
            "email": "alice@example.com",
            "phone_number": "+1 555",
            "credit_card_number": "4111",
            "ip_address": "10.1.2.3",
        }
    }
