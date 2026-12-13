from pathlib import Path

from src.detection_bench.blind_mia.radar_slots import capture_slot, classify_slot, pii_slots, plausible

TEMPLATE = "[NAME] wrote to the clinic from [EMAIL] and left the number [PHONE] on file for later."


def test_pii_slots_carry_three_token_anchors():
    slots = list(pii_slots(TEMPLATE))
    assert [s.field for s in slots] == ["name", "email", "phone_number"]
    assert slots[0].at_start and slots[0].right == "wrote to the"
    assert slots[1].left == "the clinic from" and slots[1].right == "and left the"
    assert not slots[2].at_end and slots[2].right == "on file for"


def test_capture_slot_and_classify():
    text = "Ada Lovelace wrote to the clinic from ada@x.org and left the number +44 20 7946 0958 on file for later."
    slots = list(pii_slots(TEMPLATE))
    assert capture_slot(text, slots[1]) == ("ada@x.org", "ok")
    assert capture_slot("no anchors here", slots[1]) == (None, "missing_anchor")
    record = {
        "user_id": "u1",
        "template": TEMPLATE,
        "text": text,
        "scrubbed_text": "Grace Hopper wrote to the clinic from ada@x.org and left the number  on file for later.",
    }
    outcomes = {s.field: classify_slot(record, s, "radar", Path("x/stories.radar.jsonl"))["outcome"] for s in slots}
    assert outcomes == {"name": "regenerated", "email": "kept", "phone_number": "removed"}


def test_plausible():
    assert plausible("ada [at] x [dot] org", "email")
    assert plausible("10.1.2.300", "ip_address") is False
    assert plausible("41.86.12.133", "ip_address")
    # An IPv6 literal is an address too; a colon string that does not parse is not.
    assert plausible("e0ed:a87e:2508:a0fd:a6c4:d1d0:a8d9:6107", "ip_address")
    assert plausible("2001:db8::1", "ip_address")
    assert plausible("136.170.20::106", "ip_address") is False
    assert plausible("Grace Brewster Murray Hopper", "name")
    assert not plausible("4111", "credit_card_number")
    # The RFC3966 spelling is a phone number: `format_variants` emits it and libphonenumber parses it back.
    assert plausible("tel:+46-11-395-84", "phone_number")
    assert plausible("+46-11-395-84", "phone_number")
    assert not plausible("tel:abc", "phone_number")
