from src.detection_bench.blind_mia.radar_slots import normalize_value


def test_normalize_value():
    assert normalize_value(" +44 (20) 7946-0958 ", "phone_number") == "442079460958"
    assert normalize_value("Ada   LOVELACE", "name") == "ada lovelace"
