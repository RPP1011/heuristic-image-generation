"""Use evidence below a measured waist to extend a truncated upper body."""

import json
from functools import lru_cache

import cv2 as cv
import numpy as np

from .sky_cells import HERE

levels = np.arange(1.75, 7.51, 0.25)


@lru_cache(None)
def axes():
    return np.meshgrid(
        np.arange(-32, 33, dtype="f") / 8, np.arange(-12, 81, dtype="f") / 8
    )


def measurements(gray, x, y, d):
    """Compare the center, sides and surround at quarter-head intervals.

    Summarize both absolute and signed changes within and across bands.
    A single threshold vote uses one of these integer comparisons.
    """
    u, v = axes()
    g = cv.remap(
        gray.astype("f"),
        (x + d * u).astype("f"),
        (y + d * v).astype("f"),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    )
    h = cv.GaussianBlur(g, (5, 5), 0.8)
    dy, dx = np.gradient(h)
    mag = np.hypot(dx, dy)
    den = cv.blur(mag, (11, 11)) + 2
    ex = dx / (den + mag * 0.5)
    ey = dy / (den + mag * 0.5)
    diff = ex**2 - ey**2
    t = {}
    for k, a in [
        ("h", abs(ey)),
        ("v", abs(ex)),
        ("dir", diff),
        ("energy", abs(dx) / (abs(dx) + 12)),
        ("flat", abs(dy) / (abs(dy) + 12)),
    ]:
        mid = a[:, 27:38].mean(1)
        near = 0.5 * (a[:, 20:27].mean(1) + a[:, 38:45].mean(1))
        far = 0.5 * (a[:, 6:20].mean(1) + a[:, 45:59].mean(1))
        t[k + "center"] = mid
        t[k + "sides"] = near
        t[k + "gain"] = (mid + near) * 0.5 - far
        t[k + "surround"] = far
    t["across"] = abs(ey[:, 24:41].mean(1))
    t["outside"] = np.maximum(abs(ey[:, 8:24].mean(1)), abs(ey[:, 41:57].mean(1)))
    for span in (7, 12, 17):
        left, right = ex[:, 32 - span : 30], ex[:, 35 : 33 + span]
        high = np.maximum(
            np.minimum(left.max(1), -right.min(1)),
            np.minimum(-left.min(1), right.max(1)),
        )
        t["opposed" + str(span)] = high
        t["continuous" + str(span)] = abs(left.mean(1) - right.mean(1))
        l, b = (
            g[:, 32 - span - 4 : 32 - span + 1].mean(1),
            g[:, 32 + span : 37 + span].mean(1),
        )
        a = g[:, 29:36].mean(1)
        delta = np.minimum(abs(a - l), abs(a - b))
        t["contrast" + str(span)] = delta / (delta + 24)
        t["contrast_sign" + str(span)] = ((a - l) * (a - b) > 0).astype("f")
    t["symmetric"] = abs(h[:, 17:32] - h[:, 47:32:-1]).mean(1) / 65
    t["ridge"] = np.maximum(ex[:, 17:31], -ex[:, 47:33:-1]).mean(1)
    t["ridge_opposite"] = np.maximum(-ex[:, 17:31], ex[:, 47:33:-1]).mean(1)
    y0 = np.rint((levels + 1.5) * 8).astype(int)
    values = np.stack(list(t.values()))
    short = cv.blur(values, (5, 1))
    base = short[:, y0]
    block = cv.blur(values, (13, 1))[:, y0]
    previous = short[:, y0 - 7]
    following = short[:, y0 + 7]
    result = {
        "height": levels / 6,
        "remain": ((len(gray) - y) / d - levels) / 5,
        "width": np.full(len(levels), d / 23),
    }
    for lab, data in [
        ("here", base),
        ("mean", block),
        ("above", previous),
        ("below", following),
        ("step", previous - following),
        ("local", base - (previous + following) * 0.5),
    ]:
        for name, z in zip(t, data):
            result[lab + "_" + name] = z
    return {
        k: np.rint(z * 90).clip(-127, 127).astype("i2")[:, None]
        for k, z in result.items()
    }


@lru_cache(maxsize=1)
def parameters():
    return json.loads((HERE / "hem_votes.json").read_bytes())


def votes(gray, x, y, d):
    f = measurements(gray, x, y, d)
    data = parameters()
    return (
        sum(np.where(f[k] > s, w, -w) for k, s, w in data["tests"]).ravel()
        / data["units"]
    )


def continuation(g, cx, y, d, stop):
    """Measure how strongly the proposed extension follows upright structure."""
    u, v = axes()
    patch = cv.remap(
        g.astype("f"),
        (cx + d * u).astype("f"),
        (y + d * v).astype("f"),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    )
    a = cv.GaussianBlur(patch, (5, 5), 0.85)
    dx = a[:, 3:] - a[:, :-3]
    dy = a[3:] - a[:-3]
    end = int(12 + 8 * np.clip(stop, 3.5, 5.8))
    band = dx[36:end, 15:47]
    vertical = abs(band).mean() / (abs(dy[34 : end - 2, 16:48]).mean() + 2.0)
    span = (abs(band.mean(0)).max() + 1) / (abs(band).mean() + 4)
    left, right = band[:, :12].mean(1), band[:, -12:].mean(1)
    parallel = (left @ right) / (np.linalg.norm(left) * np.linalg.norm(right) + 1)
    return float(vertical), float(span), float(parallel)


def extend(gray, body, head, others=()):
    """Retain head, neck and shoulders, and move only the two lowest vertices."""
    if len(body) != 10:
        return
    x, y = (head.min(0) + head.max(0)) * 0.5
    d = np.ptp(head[:, 0]) / 1.02
    if d < 4:
        return
    room = (len(gray) - y) / d
    cx, old = body[4:6].mean(0)
    width = (body[5, 0] - body[4, 0]) / d
    if room < 3.55 or abs((old - y) / d - 3.35) > 0.12 or width <= 0:
        return
    # The original shoulder model ends at 3.35 widths. Stop before a
    # full standing pose, which requires independent leg evidence.
    v = votes(gray, x, y, d)
    valid = (levels >= 3.35) & (levels <= min(room, 5))
    support = np.where(valid, v - 0.5, 0).cumsum()
    k = int(support.argmax())
    if support[k] <= 1 or levels[k] < 3.75:
        return
    estimate = (
        levels[
            min(int(np.where(levels <= room, v, 0).cumsum().argmax()), len(levels) - 1)
        ]
        + 0.125
    )
    orientation, edge, parallel = continuation(gray, cx, y, d, min(room, estimate))
    if orientation <= 0.8:
        return
    crowded = False
    for neighbor in others:
        u, w = (neighbor.mean(0) - [x, y]) / d
        if abs(u) < 3 and abs(w) < 3:
            crowded = True
        if abs(u) < 1.1 and 1 < w < levels[k] + 0.6:
            return
    if not (room < 7 and width <= 3) and (crowded or edge <= 2 or parallel > 0.5):
        return
    new = body.copy()
    new[4:6, 1] = min(len(gray), y + d * (levels[k] + 0.125))
    new[4:6, 0] = 0.85 * new[4:6, 0] + 0.15 * x
    return new, {
        "extent_vote": round(float(support[k]), 4),
        "vertical_support": round(orientation, 4),
        "sustained_edge": round(edge, 4),
    }


def refine(gray, items):
    """Never replace directly measured legs or extend through another head."""
    heads = {
        p["parent"]: q
        for p, q, _ in items.rows
        if p.get("role") == "person_head" and "parent" in p
    }
    legs = {p.get("parent") for p, _, _ in items.rows if p.get("role") == "leg"}
    scale = items.size / gray.shape[1::-1]
    count = 0
    for j, h in heads.items():
        part, q, t = items.rows[j]
        if part.get("role") != "person" or j in legs:
            continue
        result = extend(
            gray,
            q / scale,
            h / scale,
            (other / scale for k, other in heads.items() if k != j),
        )
        if result is None:
            continue
        poly, details = result
        items.rows[j] = (part, poly * scale, {**t, **details})
        count += 1
    return count
