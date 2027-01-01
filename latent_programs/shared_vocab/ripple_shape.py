"""Estimate a broad rippled water surface from oriented changes in texture."""

import json
from functools import lru_cache

import cv2 as cv
import numpy as np

from .sky_cells import HERE


def changes(g):
    """Compare fine structure across and along waves, without color or absolute tone."""
    g = g.astype("f")
    u = abs(np.diff(g, axis=1))
    v = np.diff(g, axis=0)
    recur = np.minimum(abs(v[:-1]), abs(v[1:])) * (v[:-1] * v[1:] < 0)
    a = g - cv.blur(g, (1, 5))
    b = g - cv.blur(g, (5, 1))

    def blur(t):
        return cv.blur(t, (21, 13), borderType=cv.BORDER_REFLECT)

    def avg(x):
        return cv.resize(blur(x), (g.shape[1], g.shape[0]))

    x, y = avg(u), avg(abs(v))
    m, n = blur(abs(a)), blur(abs(b))
    density = m / np.sqrt(1 + blur(a * a))

    def along(k):
        return avg(abs(a[:, k:] - a[:, :-k]))

    def across(k):
        return avg(abs(a[k:] - a[:-k]))

    lag1, lag4, lag12 = map(along, (1, 4, 12))
    cross = across(3)
    return {
        "orientation": (y + 1) / (x + y + 2),
        "axis": (m + 1) / (m + n + 2),
        "reversal": avg(recur) / (y + 0.2),
        "density": density,
        "variation": m / (m + 6),
        "short": lag1 / (m + lag1 + 0.5),
        "middle": lag4 / (m + lag4 + 0.5),
        "spread": lag12 / (lag12 + lag1 + 0.5),
        "transverse": cross / (m + cross + 0.5),
        "rough": avg((abs(v) > 2.5).astype("f")),
        "relative": m / (m + y + 0.5),
    }


def features(g):
    return band_features(changes(g))


def band_features(grids):
    """Ten horizontal bands. Separate local ripples from isolated parallel rails."""
    rows = {}
    for k, t in grids.items():
        a = cv.resize(t, (9, 10), interpolation=cv.INTER_AREA)
        mean = a.mean(1)
        rows[k] = mean
        rows[k + "_range"] = a.std(1) * 2
        rows[k + "_neighbors"] = np.convolve(
            np.pad(mean, 1, mode="edge"), [0.3, 0.4, 0.3], "valid"
        )
    return {
        key: np.rint((a - 0.5) * 250).clip(-127, 127).astype("i2")[:, None]
        for key, a in rows.items()
    }


@lru_cache(maxsize=1)
def parameters():
    return json.loads((HERE / "ripple_votes.json").read_bytes())


def votes(grids):
    data = parameters()
    f = band_features(grids)
    return (
        sum(
            np.where(f[key] > threshold, weight, -weight)
            for key, threshold, weight in data["tests"]
        ).ravel()
        / data["units"]
    )


def strips(grid):
    return np.interp(np.arange(10) + 0.5, (np.arange(16) + 0.5) / 1.6, grid.mean(1))


def interval(bands, patches):
    """Choose one contiguous surface. Strong patches on either side can bridge a gap."""
    o, t, r, d, s, m, w, h = (
        patches[key]
        for key in (
            "orientation",
            "axis",
            "reversal",
            "density",
            "short",
            "middle",
            "spread",
            "rough",
        )
    )
    crests = (
        (o > 146)
        & (t > 144)
        & (r > 65)
        & (d > 161)
        & (h > 85)
        & (s < 103)
        & (w > 127)
        & (m > 61)
    )
    support = (
        (o > 143) & (t > 140) & (r > 48) & (d > 151) & (h > 70) & (s < 110) & (w > 121)
    )
    cost = (
        bands.clip(-1.4, 1.75) * 0.55
        + strips(crests) * 1.8
        + strips(support) * 0.7
        - 0.86
    )
    acc = np.r_[0, np.cumsum(cost)]
    l, rgt = np.unravel_index(
        np.triu(acc[None, :] - acc[:, None], 3).argmax(), (11, 11)
    )
    score = acc[rgt] - acc[l]
    if score < 5.25:
        return
    paired = (o > 164) & (t > 155) & (r > 67)
    reliable = paired[round(l * 1.6) : round(rgt * 1.6)].mean()
    avg = bands[l:rgt].mean()
    if not (avg >= 1.1 or (score > 11 and avg > 0.8) or (score > 9 and reliable > 0.7)):
        return
    loose = strips((o > 133) & (t > 136) & (r > 37) & (d > 137) & (h > 73))
    if l and loose[l - 1] > 0.43:
        l -= 1
    if rgt < 10 and loose[rgt] > 0.37:
        rgt += 1
    return int(l), int(rgt), float(score), float(avg), float(reliable)


def repeating_bars(region):
    """Reject stable transverse spacing, allowing it to vary with perspective.

    Use at least three repeats even at the longest tested period. The
    height of each column must be sufficient for the comparison.
    """
    if len(region) < 48:
        return False
    g = region.astype("f")
    residual = cv.blur(g - cv.blur(g, (1, 9)), (9, 1))
    best = np.zeros(g.shape[1])
    for step in range(4, 17):
        a, b = residual[:-step], residual[step:]
        mag = np.sqrt((a * a).sum(0) * (b * b).sum(0) + 1)
        best = np.maximum(best, (a * b).sum(0) / mag)
    return bool((best > 0.35).mean() >= 0.75)


def estimate(gray, *, grids=None):
    """A single background layer, unoccluded by later edits to foreground objects."""
    height, width = gray.shape
    if min(height, width) < 40:
        return
    if grids is None:
        grids = changes(gray)
    patches = {
        k: np.rint(cv.resize(x, (14, 16), interpolation=cv.INTER_AREA) * 250)
        for k, x in grids.items()
    }
    found = interval(votes(grids), patches)
    if found is None:
        return
    start, end, score, avg, reliable = found
    top, bottom = round(start * height / 10), round(end * height / 10)
    region = gray[top:bottom].astype("f")
    # Smooth asphalt punctuated by straight lines also yields strong votes.
    if np.quantile(abs(np.diff(region, axis=1)).mean(1), 0.2) < 1.6:
        return
    if repeating_bars(region):
        return
    lines = cv.createLineSegmentDetector(0).detect(gray[top:bottom])[0]
    if lines is not None:
        x, y, u, v = lines.reshape(-1, 4).T
        length = np.hypot(x - u, y - v)
        diagonal = (length > 0.5 * width) & (abs(y - v) > 0.07 * length)
        if (
            diagonal.any() or (length > 0.66 * width).sum() >= 2
        ) and bottom - top < 0.5 * height:
            return
    return top, bottom, score, avg, reliable


def combined(gray):
    """Prefer the original surface when supported, sharing its patches."""
    from . import swell_shape

    if min(gray.shape) < 40:
        return
    grids = changes(gray)
    return estimate(gray, grids=grids) or swell_shape.estimate(gray, grids)


def propose(gray, *, water=None):
    fit = combined(gray) if water is None else water
    if fit is None:
        return
    top, bottom, score, avg, reliable, *rule = fit
    w = gray.shape[1]
    yield (
        score,
        [("water", np.array([[0, top], [w, top], [w, bottom], [0, bottom]], "f"))],
        {
            "band_vote": round(avg, 4),
            "repeated_ridges": round(reliable, 4),
            **({"object_rule": rule[0]} if rule else {}),
        },
    )
