"""Estimate a line and a compact, attached color profile on partial observations."""

import numpy as np
from scipy.stats import theilslopes

from .program import basis, coordinates

TRAIN = np.r_[104:136, 160:200]
HOLD = np.arange(136, 160)
FAR = np.arange(200, 256)
TOP, BOTTOM = 88, 140
NAMES = ["level", "tilted", "section", "varying"]


def measure(strip):
    """Vertical edge location in pixel-edge coordinates, weighted to subpixel accuracy."""
    l = strip @ np.array([0.299, 0.587, 0.114])
    grad = -np.diff(l, axis=0)
    cols = np.arange(grad.shape[1])
    peak = grad.argmax(0)
    idx = np.clip(peak[None] + np.arange(-1, 2)[:, None], 0, len(grad) - 1)
    w = np.maximum(0, grad[idx, cols])
    return TOP + 1 + np.sum(idx * w, axis=0) / np.maximum(1, w.sum(0))


def fit_axis(strip):
    x = TRAIN + 0.5
    pos = measure(strip)
    cx = 152
    slope = theilslopes(pos, x)[0]
    cy = np.median(pos - slope * (x - cx))
    return {
        "center_px": [cx, round(float(cy), 2)],
        "span_px": 96,
        "slope": round(float(slope), 5),
        "width_change": 0,
    }


def profile(axis, x, y, pixels, knots, variable=False):
    t, d = coordinates(axis, x, y)
    b = basis(d, knots)
    design = np.column_stack([b, t[:, None] * b]) if variable else b
    params = np.linalg.lstsq(design, pixels, rcond=None)[0]
    cost = np.square(design @ params - pixels).mean()
    return cost, params


def encode_section(axis, knots, params, labels):
    n = len(knots)
    stops = []
    for j, (off, name) in enumerate(zip(knots, labels, strict=True)):
        row = {
            "name": name,
            "offset_px": float(off),
            "rgb": np.rint(params[j]).clip(0, 255).astype(int).tolist(),
        }
        if len(params) > n:
            row["rgb_change"] = np.rint(params[j + n]).astype(int).tolist()
        stops.append(row)
    return {"axis": axis, "section": stops}


def fit(strip):
    if strip.shape != (BOTTOM - TOP, len(TRAIN), 3):
        raise ValueError("Only the selected columns should enter inference")
    axis = fit_axis(strip)
    x, y = np.meshgrid(TRAIN + 0.5, np.arange(TOP, BOTTOM) + 0.5)
    _, d = coordinates(axis, x, y)
    ok = (d >= -15) & (d <= 6)
    inputs = x[ok], y[ok], strip[ok].astype(float)
    # Use the same two colors for the folded and level ablations.
    knots = [-0.85, 0.85]
    _, params = profile(axis, *inputs, knots)
    pair = encode_section(axis, knots, params, ["upper", "front"])
    programs = [{**pair, "axis": {**axis, "slope": 0}}, pair]
    # Find a valley and plateau in the upper part of the profile.
    # Their offsets are shared by all columns and both later stages.
    labels = ["back", "recess", "lit_top", "lip", "front", "lower"]
    best = np.inf
    for trough in np.arange(-13, -4.9, 0.5):
        for peak in np.arange(trough + 1.5, -1.9, 0.5):
            pts = [-15, trough, peak, -0.85, 0.85, 6]
            cost, beta = profile(axis, *inputs, pts)
            if cost < best:
                best, knots, params = cost, pts, beta
    programs.append(encode_section(axis, knots, params, labels))
    best = np.inf
    for amount in np.arange(-40, 41, 2):
        a = {**axis, "width_change": float(amount / 100)}
        cost, beta = profile(a, *inputs, knots, variable=True)
        if cost < best:
            best, params, selected = cost, beta, a
    programs.append(encode_section(selected, knots, params, labels))
    return dict(zip(NAMES, programs, strict=True))
