from src.detection_bench.blind_mia.radar_slots import Slot, capture_slot, normalize_value

TEXT = "Ada Lovelace wrote to the clinic from ada@x.org and left the number +44 20 7946 0958 on file."


def slot(left: str, right: str, *, at_start: bool = False, at_end: bool = False) -> Slot:
    return Slot(placeholder="", field="", left=left, right=right, at_start=at_start, at_end=at_end)


def test_capture_slot():
    email = slot("the clinic from", "and left the")
    assert capture_slot(TEXT, email) == ("ada@x.org", "ok")
    assert capture_slot(TEXT, slot("", "wrote to the", at_start=True)) == ("Ada Lovelace", "ok")
    assert capture_slot(TEXT, slot("the number", "", at_end=True)) == ("+44 20 7946 0958 on file.", "ok")
    assert capture_slot("no anchors here", email) == (None, "missing_anchor")
    assert capture_slot(TEXT + " " + TEXT, email) == (None, "nonunique_anchor")
    assert capture_slot(TEXT, slot("", "and left the")) == (None, "short_anchor")


def test_normalize_value():
    assert normalize_value(" +44 (20) 7946-0958 ", "phone_number") == "442079460958"
    assert normalize_value("Ada   LOVELACE", "name") == "ada lovelace"
