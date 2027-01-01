"""Inspect the local upright detector at an existing peak without changing inference."""

import cv2 as cv

from . import stroll_shape as st
from .profile_shape import field


def contributions(rgb, size, peak):
    """Return signed feature contributions for the measured, unmodified window.

    Peak is [score, center_x, top, height] from stroll_shape.peaks. The padded
    pyramid matters: resizing a cropped patch changes local normalization.
    Check against the captured score so a mismatched grid, peak or photo fails.
    """
    score, center, top, height = peak
    if height <= 0:
        raise ValueError("Expected a positive window height")
    width, rows = size
    h = round(rows * st.span / height)
    level = min(st.levels, key=lambda k: abs(int(rows * st.span / k + 0.5) - h))
    w = int(width * st.span / level + 0.5)
    x = round((center * w / width + 8 - st.W / 2) / st.S)
    y = round((top * h / rows + 7 - (st.H - st.span) / 2) / st.S)
    if min(x, y) < 0 or h != int(rows * st.span / level + 0.5):
        raise ValueError("Peak lies outside the scan pyramid")
    gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    scaled = cv.resize(
        gray, (w, h), interpolation=cv.INTER_AREA if len(gray) > h else cv.INTER_LINEAR
    )
    cells = field(cv.copyMakeBorder(scaled, 7, 7, 8, 8, cv.BORDER_REPLICATE))
    weights, bias = st.template()
    patch = cells[y : y + weights.shape[0], x : x + weights.shape[1]]
    if patch.shape != weights.shape:
        raise ValueError("Window exceeds the feature grid")
    terms = weights.astype(float) * patch
    if abs(float(bias) + terms.sum() - score) > 2e-5:
        raise ValueError("Window does not reproduce the recorded template score")
    return terms


def bands(terms):
    """Partition the dot product by fixed grid rows. These are not part labels."""
    return {
        name: float(terms[a:b].sum())
        for name, a, b in [
            ("top_margin", 0, 2),
            ("upper", 2, 5),
            ("middle", 5, 9),
            ("lower", 9, 13),
            ("base_margin", 13, 15),
        ]
    }
