"""Recover wave fields whose fine ridges are interrupted or softened."""

import json
from functools import lru_cache

import cv2 as cv
import numpy as np

from .sky_cells import HERE


def features(g):
    """Measure direction, reversals, and column similarity at three spacings."""
    g = g.astype("f")

    def cells(a):
        return cv.resize(a, (12, 10), interpolation=cv.INTER_AREA)

    def avg(a):
        return cv.blur(a, (13, 11))

    fields = {}

    def split(k, a):
        b = cells(a)
        t = np.sort(b, axis=1)
        fields[k] = b.mean(1)
        fields[k + "_range"] = 2 * b.std(1)
        fields[k + "_low"] = t[:, 2]
        fields[k + "_high"] = t[:, -3]

    for k in [1, 2, 4]:
        dx = g[:, k:] - g[:, :-k]
        dy = g[k:] - g[:-k]
        u = avg(abs(dx))
        v = avg(abs(dy))
        rev = avg(np.minimum(abs(dy[k:]), abs(dy[:-k])) * (dy[k:] * dy[:-k] < 0))
        prefix = str(k) + "_"
        split(prefix + "reversals", rev / (v[k:] + 0.5))
        split(prefix + "variation", v / (v + 9))
        split(prefix + "oriented", (v[:, :-k] + 2) / (v[:, :-k] + u[:-k] + 4))
        split(prefix + "coverage", v / np.sqrt(1 + avg(dy * dy)))
        split(prefix + "edges", u / np.sqrt(1 + avg(dx * dx)))
        split(prefix + "consistency", abs(avg(dy)) / (v + 1))
        split(prefix + "axis", abs(avg(dx)) / (u + 1))
        # How much does a horizontally displaced profile change?
        for d in [3, 9]:
            shift = abs(dy[:, d:] - dy[:, :-d])
            a = avg(shift)
            split(prefix + "jump" + str(d), a / (a + v[:, d:] + 0.5))
        if k == 1:
            vx = cells(v)
            ux = cells(u)
            rv = cells(rev)
        else:
            vy = cells(v)
            uy = cells(u)
            ry = cells(rev)
            for label, t in [
                ("slope", vx / (vx + vy + 1.0)),
                ("side", ux / (ux + uy + 1.0)),
                ("profile", rv / (rv + ry + 0.5)),
            ]:
                fields[prefix + label] = t.mean(1)
                fields[prefix + label + "_range"] = 2 * t.std(1)

    f = np.stack(list(fields.values()))
    smooth = (
        0.25 * (np.hstack((f[:, 0:1], f[:, :-1])) + np.hstack((f[:, 1:], f[:, -1:])))
        + 0.5 * f
    )
    data = np.rint((np.vstack((f, smooth)) - 0.5) * 250).clip(-127, 127).astype("i1")
    keys = [*fields, *(k + "_neighbors" for k in fields)]
    return dict(zip(keys, data[:, :, None], strict=True))


@lru_cache(maxsize=1)
def parameters():
    return json.loads((HERE / "swell_votes.json").read_bytes())


def interval(v):
    """Return the strongest contiguous interval of at least three bands."""
    running = np.r_[0, np.cumsum(v - 0.18)]
    d = running[None, :] - running[:, None]
    start, end = np.unravel_index(np.triu(d, 3).argmax(), d.shape)
    if start == end:
        return
    score = d[start, end] / np.sqrt(end - start)
    if score >= 0.8:
        return int(start), int(end), float(score)


def straight_edges(region):
    """Reject runways and other rigid boundaries."""
    lines = cv.createLineSegmentDetector(0).detect(region)[0]
    if lines is None:
        return False
    dx, dy = abs(lines.reshape(-1, 4)[:, 2:] - lines.reshape(-1, 4)[:, :2]).T
    lengths = np.hypot(dx, dy) / region.shape[1]
    return (lengths > 0.47).sum() >= 2 or ((lengths > 0.42) & (dy > dx * 0.08)).any()


def support(grids, start, end, score):
    """Require ridges across both rows and columns, allowing an interruption."""
    o, t, rv, d, h, b, w = [
        cv.resize(grids[k], (14, 16), interpolation=cv.INTER_AREA)[
            round(start * 1.6) : round(end * 1.6)
        ]
        * 250
        for k in (
            "orientation",
            "axis",
            "reversal",
            "density",
            "rough",
            "short",
            "spread",
        )
    ]
    keep = (
        (o > 145)
        & (t > 141)
        & (rv > np.maximum(27, 1.35 * b - 47))
        & (d > 156)
        & (h > 77)
        & (b < 105)
        & (w > 124)
    )
    firm = keep & (o > 154) & (t > 150) & (rv > np.maximum(31, 1.4 * b - 43))
    reliable = firm.mean()
    if (
        keep.mean() < 0.32
        or reliable < 0.18
        or (firm.mean(0) > 0.23).mean() < 0.35
        or (keep.mean(1) > 0.48).mean() < 0.32
        or (firm.mean(1) > 0.3).mean() < 0.26
        or score + 0.95 * keep.mean() + 0.85 * reliable < 2.25
    ):
        return
    if score >= 1.75 or reliable >= 0.55:
        return float(reliable)


def estimate(gray, grids):
    from . import ripple_shape as ripple

    f = features(gray)
    data = parameters()
    v = (
        sum(np.where(f[k] > t, w, -w) for k, t, w in data["tests"]).ravel()
        / data["units"]
    )
    candidate = interval(v)
    if not candidate:
        return
    start, end, score = candidate
    top, bottom = [round(len(gray) * i / 10) for i in (start, end)]
    region = gray[top:bottom]
    if score >= 1.55:
        reliable = support(grids, start, end, score)
        if (
            reliable is not None
            and np.quantile(abs(np.diff(region.astype("f"), axis=1)).mean(1), 0.2)
            >= 1.1
            and not ripple.repeating_bars(region)
            and not straight_edges(region)
        ):
            return (
                top,
                bottom,
                score,
                float(v[start:end].mean()),
                reliable,
                "ridges at multiple spacings with broad patch support",
            )

    # Adjacent columns still agree, but the smallest troughs are weak.
    # Restore local contrast twice and retest the original rule.
    if (
        grids["reversal"][top:bottom].mean() > 0.26
        or grids["short"][top:bottom].mean() > 0.288
    ):
        return
    x = gray.astype("f")
    for _ in range(2):
        x = x - 0.18 * cv.Laplacian(x, cv.CV_32F)
    fit = ripple.estimate(np.rint(x).clip(0, 255).astype("u1"))
    if fit is None:
        return
    t, b = fit[:2]
    if b - t < 0.7 * len(gray) and straight_edges(gray[t:b]):
        return
    return (*fit, "broad wave profile confirmed after recovering fine contrast")
