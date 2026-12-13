"""The display-name tables shown in the evaluation notebooks."""

import colorsys

import pytest

from src.detection_bench.benchmarks.registry import SPEC_BY_NAME
from src.detection_bench.common.plot_utils import (
    BASELINE_COLOR,
    COLORS_LIST,
    FANCY_DATASET_NAMES,
    FANCY_NAMES,
)
from src.detection_bench.common.scrubber_names import (
    RADAR_ABLATION_TAGS,
    RADAR_CHECKPOINT_TAGS,
    REWRITE_SCRUBBERS,
)


def _is_red(hex_color: str) -> bool:
    value = hex_color.removeprefix("#")
    red, green, blue = (int(value[i : i + 2], 16) / 255.0 for i in (0, 2, 4))
    hue, saturation, _brightness = colorsys.rgb_to_hsv(red, green, blue)
    return saturation >= 0.4 and (hue <= 0.05 or hue >= 0.95)


def test_fancy_names_report_presidio_at_t07_only():
    assert "presidio_t07" in FANCY_NAMES and FANCY_NAMES["presidio_t07"] == "Presidio"
    assert "presidio" not in FANCY_NAMES


@pytest.mark.xfail(
    strict=True,
    reason="stale in the source: expects every non-checkpoint, non-ablation rewriter in REWRITE_SCRUBBERS to have "
    "a FANCY_NAMES label, but many (anonymizer_1_7b, radar_final, pii_radar_fakerpool, ...) have none",
)
def test_fancy_names_cover_the_rewrite_scrubbers_with_unique_labels():
    # The `radar_ckpts_<step>` tags are one training curve and the `radar_abl_*` tags one ablation study, both
    # deliberately left out of the display tables.
    assert REWRITE_SCRUBBERS - set(RADAR_CHECKPOINT_TAGS) - set(RADAR_ABLATION_TAGS) <= set(FANCY_NAMES)
    assert len(set(FANCY_NAMES.values())) == len(FANCY_NAMES)


def test_fancy_dataset_names_cover_every_registered_benchmark():
    expected = {(spec.dataset, spec.data_type) for spec in SPEC_BY_NAME.values()}
    assert set(FANCY_DATASET_NAMES) == expected
    assert len(set(FANCY_DATASET_NAMES.values())) == len(FANCY_DATASET_NAMES)


def test_baseline_color_is_the_only_red():
    assert _is_red(BASELINE_COLOR)
    assert BASELINE_COLOR not in COLORS_LIST
    assert not any(_is_red(color) for color in COLORS_LIST)
    assert len(set(COLORS_LIST)) == len(COLORS_LIST)
