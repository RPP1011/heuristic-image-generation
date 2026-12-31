"""Compare the same signed edit against the colors of its eight supports."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from .crossing import TIMES
from .program import colors


def evidence(model, selection):
    """Two appearance cues from the stored scene. No extra program bytes."""
    ids = np.asarray(selection)
    if ids.shape != (64,) or not np.array_equal(
        model.cloud[ids, 5] >> 5, np.repeat(np.arange(8), 8)
    ):
        raise ValueError("expected eight consecutive supports from each observation")
    groups = colors(model.cloud[ids]).astype(float).reshape(8, 8, 3) * (255 / 31)
    avg = groups.mean(1)
    cost = np.abs(groups[:, :, None, :] - groups[1, None, :, :]).mean(-1)
    # Pair each source color once. Repeated support cannot explain a whole patch.
    matched = np.array(
        [matrix[linear_sum_assignment(matrix)].mean() for matrix in cost]
    )
    return {
        "mean": np.abs(avg - avg[1]).mean(1),
        "matched": matched,
        "ordered": np.diagonal(cost, axis1=1, axis2=2).mean(1),
    }


def decide(values, t, cut=35):
    if not np.isfinite(t) or not np.isfinite(cut):
        raise ValueError("invalid time or threshold")
    risk = float(np.interp(t, TIMES, values))
    return risk <= cut, risk
