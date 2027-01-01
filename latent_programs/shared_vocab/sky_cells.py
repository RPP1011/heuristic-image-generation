"""Estimate top-connected sky using local structure and neighboring bands."""

import json
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np

HERE = Path(__file__).resolve().parents[1] / "run/shared_vocab"


def features(gray, n=10):
    """One matrix per statistic. The learned thresholds are in these units."""
    g = gray.astype("f")
    dx = cv.Sobel(g, -1, 1, 0) / 8
    dy = cv.Sobel(g, -1, 0, 1) / 8
    m = cv.magnitude(dx, dy)
    # Strong, straight edges often enclose indoor space. Measure both axes.
    h, v = abs(dy), abs(dx)
    fields = np.stack(
        [
            g,
            g**2,
            abs(g - cv.blur(g, (3, 3))),
            h,
            v,
            dy,
            m > 3,
            m > 10,
            (h > 6) & (h > 3 * v),
            (v > 6) & (v > 3 * h),
        ],
        axis=-1,
    )
    fields = np.concatenate(
        [
            cv.resize(fields[:, :, i : i + 4], (n, n), interpolation=cv.INTER_AREA)
            for i in range(0, 10, 4)
        ],
        axis=2,
    ).transpose(2, 0, 1)
    lum, sq, fine, h, v, sign, detail, edges, horiz, vert = fields
    sd = np.sqrt(np.maximum(sq - lum**2, 0))
    y = (np.arange(n)[:, None] + 0.5) / n
    rows = {}

    def add(name, val):
        rows[name] = np.broadcast_to(val, (n, n))

    add("depth", y * 100)

    def aggregate(key, f):
        above = f.cumsum(0) / np.arange(1, n + 1)[:, None]
        below = f[::-1].cumsum(0)[::-1] / np.arange(n, 0, -1)[:, None]
        top = f[: max(1, n // 5)].mean()
        low = f[n // 2 :].mean()
        add(key, f)
        add("strip_" + key, above)
        add("across_" + key, f.mean(1, keepdims=True))
        add("below_" + key, below)
        add("transition_" + key, below - above)
        add("upper_" + key, top)
        add("balance_" + key, low - top)

    for k, a in [
        ("contrast", sd),
        ("fine", fine * 8),
        ("texture", detail * 100),
        ("edges", edges * 100),
        ("vertical", vert * 200),
        ("horizontal", horiz * 200),
        ("direction", (h - v) * 5),
        ("slope", sign * 20),
        ("relative", lum - g.mean()),
    ]:
        aggregate(k, a)
    add("cross_contrast", lum.std(1, keepdims=True))
    add("top_spread", lum[0].std())
    add("top_range", np.ptp(lum[0]))
    add("lower_spread", lum[n // 2 :].std())
    add("strip_peak", np.maximum.accumulate(sd, axis=0))
    add("next_edge", np.maximum.accumulate(sd[::-1], axis=0)[::-1])
    add("above_change", lum - lum[0])
    add("variation", abs(lum - cv.blur(lum, (3, 1))))
    add("rise", np.max(h, axis=1, keepdims=True) * 3)
    add("ridge", h.max(1).mean() * 3)
    add("level", h.mean(1).max() * 5)
    add("frame", v.mean(0).max() * 5)
    add("asymmetry", np.mean(abs(lum[0] - lum[0, ::-1])))
    add("density", np.mean(sd < 4) * 100)
    add("dense_below", np.mean(sd[n // 2 :] > 16) * 100)
    return {
        key: np.rint(value).clip(-127, 127).astype("i2") for key, value in rows.items()
    }


@lru_cache(maxsize=1)
def rules():
    return json.loads((HERE / "sky_checks.json").read_bytes())


def votes(fields, checks=None):
    checks = checks or rules()
    v = sum(
        np.where(fields[key] > threshold, weight, -weight)
        for key, threshold, weight in checks["tests"]
    )
    return v / checks["units"]


def sliver(gray):
    """Thin gaps above a textured ridge may be far smaller than one cell."""
    h, w = gray.shape
    if w < 0.85 * h or min(w, h) < 50 or gray[0].std() > 17:
        return
    g = gray[: max(h // 4, 8 + int(0.11 * h))].astype("f")
    strength = cv.blur(-cv.Sobel(g, -1, 0, 1) / 8, (5, 1))[: 1 + int(0.11 * h)]
    raw = strength.argmax(0)
    x = np.arange(w)
    peak = strength[raw, x]
    if (peak > 9).mean() < 0.85:
        return
    depth = cv.medianBlur(raw[None].astype("u1"), 9)[0].astype(int)
    if (abs(depth - raw) < 3).mean() < 0.90:
        return
    field = g[np.arange(len(g))[:, None] < depth]
    if len(field) < 2.6 * w or field.std() > 21:
        return
    if (np.abs(np.diff(depth)) > 0).sum() < w * 0.055:
        return
    gy, gx = np.gradient(g)
    dark = g[depth + 4, x]
    m = np.minimum(1, cv.magnitude(gx, gy) / 12)
    den = cv.blur(m, (9, 7))[depth + 6, x]
    if (den > 0.38).mean() < 0.65:
        return
    if field.mean() - dark.mean() < max(27, 2 * dark.std()):
        return
    # A narrow strip of wall above a sign can pass the lip test. Look for
    # sustained detail and a distinct foreground over the rest of the frame.
    scene = gray[np.arange(h)[:, None] >= depth].astype("f")
    if field.mean() - scene.mean() < 1.4 * scene.std():
        return
    if (abs(gray.astype("f") - cv.blur(gray.astype("f"), (3, 3))) > 3).mean() < 0.22:
        return
    return depth


def fit(gray, grid):
    """Follow a continuous transition near the last supported band."""
    h, w = gray.shape
    if grid[0].mean() < 1.5:
        return
    good = (grid > 0.65).cumprod(0)
    if good.sum() < 7 or good[0].sum() < 6:
        return
    depth = good.sum(0) * h / 10
    expected = np.interp(np.arange(w), w * (0.05 + 0.1 * np.arange(10)), depth)
    # In each column compare candidate edges, penalizing distance to the estimate.
    smooth = cv.GaussianBlur(gray.astype("f"), (3, 3), 0.65)
    dy = cv.Sobel(smooth, -1, 0, 1) / 8
    dx = cv.Sobel(smooth, -1, 1, 0) / 8
    edge = cv.blur(abs(dy), (5, 1))
    y = np.arange(h)[:, None]
    detail = cv.magnitude(dx, dy)
    prior = abs(y - expected) / h
    costs = np.minimum(edge, 22) - prior * 60
    raw = costs.argmax(0)
    depth = cv.medianBlur(raw[None].astype("u1"), 7)[0].astype(int)
    open_area = y < depth
    if open_area.mean() < 0.06 or open_area.mean() > 0.86:
        return
    edge_agreement = (edge[depth, np.arange(w)] >= 4).mean()
    if edge_agreement < 0.45:
        return
    field = smooth[open_area]
    if field.std() < 1.8 or (detail[open_area] > 8).mean() > 0.14:
        return
    fore = ~open_area
    if (detail[fore] > 5).mean() < 0.19:
        return
    if field.mean() + 5 < smooth[fore].mean():
        return
    # Broad horizontal texture beyond the edge favors a horizon over a wall.
    vertical = (abs(dx[fore]) > 8).mean()
    horizontal = (abs(dy[fore]) > 8).mean()
    if horizontal < 1.06 * vertical:
        return
    # A single upright edge, a cutout on paper and a smooth wall behind
    # furniture can all have a high upper-band score. Look for distributed
    # fine structure below, horizontal runs, and a coherent sky above.
    if smooth[fore].std() > 64 or (abs(np.diff(depth)) < 3).mean() < 0.88:
        return
    top = gray[: max(2, int(0.6 * np.median(depth)))]
    if np.median(top.std(1)) > 18:
        return
    if ((abs(dx) + abs(dy)) > 6).mean(1).max() < 0.75:
        return
    g = gray.astype("f")
    if abs(cv.Sobel(g, -1, 1, 0)).mean() > 0.90 * abs(cv.Sobel(g, -1, 0, 1)).mean():
        return
    fine = abs(g - cv.blur(g, (3, 3))) > 3
    support = (fine & fore).sum(0) / fore.sum(0).clip(1)
    if (support > 0.20).mean() < 0.78:
        return
    return depth


def estimate(gray):
    if min(gray.shape) < 40:
        return
    narrow = sliver(gray)
    if narrow is not None:
        return "rough ridge below a narrow upper opening", narrow
    depth = fit(gray, votes(features(gray)))
    if depth is not None:
        return "upper band votes and supported skyline", depth
