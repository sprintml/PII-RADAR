from src.detection_bench.common.countries import region_from_country_name


def test_country_names_and_aliases_resolve():
    assert region_from_country_name("finland") == "FI"
    assert region_from_country_name("FIN") == "FI"
    assert region_from_country_name("Kosovo") == "XK"
    assert region_from_country_name("") is None
