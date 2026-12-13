"""The names of the stranger-null cutoffs (`benchmarks.calibration`).

A threshold is read off a **stranger null**: the normalized Levenshtein distance between one person's value and a
random gold value of the same kind from another person. A name is the **pass rate** the cutoff concedes, the share
of stranger pairs that clear the threshold and are misfiled as a copy: `p001` lets 0.1 % of strangers through.

`DEFAULT_NAME` (`p0001`, a 0.01 % pass rate) is the headline. `p0` (no pair of the draw passes) is the extreme of a
draw, set by one record, so it is stored and bracketed rather than used. `SENSITIVITY_NAMES` bracket the headline;
`p10` to `p75` stay stored so a looser reading can be reproduced without recomputing.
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
    return dict(zip(NAMES, np.quantile(distances, list(PASS_RATE_BY_NAME.values())).tolist()))
