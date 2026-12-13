"""The one name set for the stranger-null cutoffs shared by the regeneration and the extraction analyses.

Both analyses read a threshold off a **stranger null**: the score between one person's value and something of
another person's (`benchmarks.calibration`: a normalized Levenshtein distance to a random gold value of the same
kind; `extraction.calibration`: a sliding-window similarity to the continuation the model wrote for a stranger's
prompt of the same type). A name here is the **pass rate** the cutoff concedes, the share of stranger pairs that
clear the threshold and are misfiled as a copy. `p001` lets 0.1 % of strangers through on either side, so it is
the 0.1st percentile of a distance null and the 99.9th percentile of a similarity null. One name, one false-copy
rate, whichever scale a side keeps; the percentile is a detail of the scale and never appears in a name.

`DEFAULT_NAME` is the headline on both sides: `p0001`, a 0.01 % pass rate, the "about zero" the extraction
control asks for (2026-09-15: the extraction side reads it off its unseen-target control -- masked targets and
non-member documents -- rather than off a stranger draw, so 0.01 % of the targets a model never trained on pass as
extracted; the regeneration side has no such control and reads the same name off its stranger null). `p0` (no
pair of the draw passes) is stored and bracketed rather than used: it is the extreme of a draw, set by one record.
`SENSITIVITY_NAMES` bracket the headline: `p0`, `p001` (the headline from 2026-09-13 to 2026-09-15) and `p01`
(a 1 % floor). `p10` to `p75` stay stored so a looser reading can be reproduced without recomputing.
"""

from __future__ import annotations

from types import MappingProxyType

import numpy as np
from numpy.typing import ArrayLike

PASS_RATE_BY_NAME = MappingProxyType(
    {
        "p0": 0.0,
        "p00001": 0.00001,
        "p0001": 0.0001,
        "p001": 0.001,
        "p01": 0.01,
        "p10": 0.10,
        "p25": 0.25,
        "p50": 0.50,
        "p75": 0.75,
    }
)
NAMES = tuple(PASS_RATE_BY_NAME)
DEFAULT_NAME = "p0001"
SENSITIVITY_NAMES = ("p0", "p00001", "p0001", "p001", "p01")


def distance_quantiles(distances: ArrayLike) -> dict[str, float]:
    """`name -> np.quantile(distances, pass rate)`: the distance that only that share of strangers falls below."""
    return dict(
        zip(NAMES, np.quantile(distances, list(PASS_RATE_BY_NAME.values())).tolist())
    )


def similarity_quantiles(similarities: ArrayLike) -> dict[str, float]:
    """`name -> np.quantile(similarities, 1 - pass rate)`: the similarity that only that share of strangers reaches."""
    return dict(
        zip(
            NAMES,
            np.quantile(
                similarities, [1 - rate for rate in PASS_RATE_BY_NAME.values()]
            ).tolist(),
        )
    )
