"""One name, one pass rate, on both scales of the stranger null."""

import numpy as np

from src.detection_bench.common import stranger_null


def test_names_are_ordered_by_pass_rate_and_carry_the_headline():
    rates = list(stranger_null.PASS_RATE_BY_NAME.values())
    assert rates == sorted(rates) and 0 <= rates[0] and rates[-1] < 1
    assert stranger_null.DEFAULT_NAME in stranger_null.NAMES
    assert set(stranger_null.SENSITIVITY_NAMES) <= set(stranger_null.NAMES)
    assert stranger_null.PASS_RATE_BY_NAME[stranger_null.DEFAULT_NAME] == 0.0001


def test_p0_is_the_extreme_of_the_draw_so_no_stranger_passes():
    distance = np.array([0.2, 0.5, 0.9, 0.35])
    assert stranger_null.distance_quantiles(distance)["p0"] == 0.2
    assert stranger_null.similarity_quantiles(1.0 - distance)["p0"] == 0.8
    assert not (distance < stranger_null.distance_quantiles(distance)["p0"]).any()


def test_distance_and_similarity_cutoffs_pass_the_same_share_of_strangers():
    distance = np.linspace(0.0, 1.0, 100_001)
    by_distance = stranger_null.distance_quantiles(distance)
    by_similarity = stranger_null.similarity_quantiles(1.0 - distance)
    for name, rate in stranger_null.PASS_RATE_BY_NAME.items():
        assert abs(np.mean(distance <= by_distance[name]) - rate) < 2e-5
        assert abs(np.mean((1.0 - distance) >= by_similarity[name]) - rate) < 2e-5
        assert by_distance[name] == 1.0 - by_similarity[name] or abs(by_distance[name] - (1.0 - by_similarity[name])) < 1e-9
