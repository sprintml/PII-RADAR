from src.detection_bench.common.countries import name_by_alpha2, normalize_region, region_from_country_name


def test_country_names_and_aliases_resolve():
    assert region_from_country_name("finland") == "FI"
    assert region_from_country_name("FIN") == "FI"
    assert region_from_country_name("Kosovo") == "XK"
    assert region_from_country_name("") is None


def test_normalize_region_keeps_the_territory_subtag():
    assert normalize_region("en_US") == "US"
    assert normalize_region("fr-FR") == "FR"
    assert normalize_region("USA") is None


def test_name_by_alpha2_is_the_readable_inverse():
    assert name_by_alpha2()["FI"] == "Finland"
    assert name_by_alpha2()["PL"] == "Poland"
