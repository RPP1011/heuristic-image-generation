"""Identify luminous openings with sustained side rails and a sill."""

import cv2 as cv
import numpy as np


def _rect(box):
    l, t, r, b = box
    return np.array([[l, t], [r, t], [r, b], [l, b]], float)


def _overlap(a, b):
    l, t, r, d = a
    x, y, u, v = b
    return (
        max(0, min(r, u) - max(l, x))
        * max(0, min(d, v) - max(t, y))
        / max(1, min((r - l) * (d - t), (u - x) * (v - y)))
    )


def _propose(g):
    h, w = g.shape
    seen = []
    if g[: h // 3].max() < 204:
        return
    for cut in (205, 230, 175, 245):
        region = (g > cut).astype("u1")
        region = cv.morphologyEx(region, cv.MORPH_OPEN, np.ones((3, 3), "u1"))
        for c in cv.findContours(region, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
            x, y, a, b = cv.boundingRect(c)
            if (
                y > 0.32 * h
                or y + b > 0.84 * h
                or a < 13
                or b < 16
                or a > 0.66 * w
                or not 0.34 < a / b < 2.2
            ):
                continue
            area = cv.contourArea(c)
            if area < 0.016 * w * h or area < 0.68 * a * b:
                continue
            box = (x, y, x + a, y + b)
            if any(_overlap(box, old) > 0.80 for old in seen):
                continue
            seen.append(box)
            yield box


def _support(g, box):
    x, y, u, v = box
    h, w = g.shape
    # Compare the bright interior against the frame. Search for a second
    # parallel edge on the other side of each strip.
    sides = []
    for strip, start in [
        (g[y:v], x),
        (g[y:v, ::-1], w - u),
        (g[:, x:u].T[::-1, ::-1], h - v),
        (g[:, x:u].T, y),
    ]:
        if start < 2:
            sides.append((0, 0, 0, 0, 0))
            continue
        interior = strip[:, start + 2 : start + 6].mean(1)
        flank = strip[:, max(0, start - 6) : start]
        low = flank.min(1)
        support = (interior - low > 31).mean()
        step = np.diff(strip[:, max(0, start - 3) : start + 3], axis=1).max(1)
        sharp = (step > 16).mean()
        band = strip[:, max(0, start - 13) : start]
        if band.shape[1] > 5:
            profile = band.mean(0)
            ridges = np.minimum(interior[:, None], band[:, :-4]) - band[:, 4:]
            double = (ridges > 15).mean(0).max()
            strength = np.ptp(profile)
        else:
            double = 0
            strength = 0
        sides.append((support, sharp, double, strength, np.mean(interior - low)))
    return np.array(sides)


# Rounded threshold votes from vote_rules.discover on 143 RGB-only
# judgments (41 positive photos). Each test contributes either +w or -w.
_VOTES = (
    ("global_contrast", 115.587738, 0.52943),
    ("highlights", 0.241289, 0.30072),
    ("both_jambs", 0.95, 0.35956),
    ("aspect", 0.766667, -0.28353),
    ("strong_jamb", 0.852941, 0.32105),
    ("local_contrast", 42.88528, -0.30538),
    ("lintel", 0.357143, 0.32294),
    ("light", 222.19810, 0.27223),
    ("sill_range", 55.72726, -0.23538),
    ("global_contrast", 91.784515, 0.20875),
    ("variation", 59.29396, 0.28201),
    ("local_contrast", 65.397308, -0.24432),
)


def _measure(gray):
    g = gray.astype("f")
    _h, w = gray.shape
    out = []
    for box in _propose(gray):
        x, y, u, v = box
        s = _support(g, box)
        if s[2, 0] < 0.47 or s[:2, 0].max() < 0.65:
            continue
        inner = g[y:v, x:u]
        loc = g[max(0, y - 12) : v + 12, max(0, x - 12) : u + 12]
        f = {
            "aspect": (u - x) / (v - y),
            "light": inner.mean(),
            "variation": inner.std(),
            "highlights": (inner > 220).mean(),
            "global_contrast": inner.mean() - g.mean(),
            "local_contrast": inner.mean() - loc.mean(),
            "sill_range": s[2, 3],
            "lintel": s[3, 0],
            "strong_jamb": s[:2, 0].max(),
            "both_jambs": s[:2, 1].min(),
        }
        margin = sum(
            weight if np.float32(f[key]) > np.float32(cut) else -weight
            for key, cut, weight in _VOTES
        )
        # A clipped window needs a strong surviving upright and a second
        # parallel return on the sill or jamb. Reject unsupported white patches.
        if s[2, 0] < 0.76 or s[:2, 1].max() < 0.76 or f["strong_jamb"] < 0.84:
            continue
        if min(x, w - u) > 2:
            if s[:2, 0].min() < 0.61 or f["both_jambs"] < 0.50:
                continue
        elif s[:3, 2].max() < 0.25:
            continue
        if y > 4 and s[3, 0] < 0.50:
            continue
        out.append((box, margin))
    return sorted(out)


def _choose(gray):
    windows = _measure(gray)
    # A second pane may compensate for a weak individual score only if
    # both sills align and the intervening strip is measurably darker.
    for j, (left, a) in enumerate(windows):
        x, y, u, v = left
        for right, b in windows[j + 1 :]:
            r, t, p, d = right
            if min(a, b) < -0.25 or max(a, b) < 0.25:
                continue
            if not 2 <= r - u < 0.38 * min(u - x, p - r):
                continue
            if abs(t - y) > 0.17 * (v - y) or abs(d - v) > 0.28 * (v - y):
                continue
            lo, hi = max(t, y), min(d, v)
            post = (u, lo, r, hi)
            band = gray[lo:hi]
            limit = np.minimum(band[:, u - 6 : u].mean(1), band[:, r : r + 6].mean(1))
            if (limit - band[:, u:r].min(1) > 40).mean() > 0.72:
                return [left, right], post, max(a, b)
    if windows:
        box, margin = max(windows, key=lambda z: z[1])
        if margin > 0.92:
            return [box], None, margin


def refine(rows, size, gray, rgb, *, trace=False):
    """Place a supported aperture behind the foreground and after its wall."""
    if min(gray.shape) < 40 or len(rows) > 94:
        return rows
    roles = {a.get("role") for a, _, _ in rows}
    if roles & {
        "window",
        "window_pane",
        "window_mullion",
        "sky",
        "ground",
        "road",
        "train",
        "bus",
        "truck",
        "car",
        "airplane",
        "boat",
        "water",
    }:
        return rows
    result = _choose(gray)
    if result is None:
        return rows
    panes, post, score = result
    h, w = gray.shape
    l, t, _, _ = np.min(panes, axis=0)
    _, _, r, b = np.max(panes, axis=0)
    frame = (max(0, l - 2), max(0, t - 2), min(w, r + 2), min(h, b + 2))
    pieces = [("window", "frame", frame)] + [
        ("window_pane", "panel", pane) for pane in panes
    ]
    if post:
        pieces.append(("window_mullion", "frame", post))
    if len(rows) + len(pieces) > 96:
        return rows
    walls = {"wall", "back_wall", "side_wall", "ceiling", "floor"}
    pos = 0
    front = len(rows)
    for j, (a, q, _) in enumerate(rows):
        if a.get("role") in walls:
            pos = j + 1
        else:
            pts = np.asarray(q).reshape(-1, 2) / size * (w, h)
            if _overlap((*pts.min(0), *pts.max(0)), frame) <= 0.45:
                continue
            # A small crown can hide the corner of a pair of panes. Its
            # bounding rectangle greatly overstates the occluded area.
            if (
                post is None
                or a.get("role") not in {"canopy", "plant"}
                or len(pts) < 6
                or cv.contourArea(pts.astype("f"))
                > 0.25 * (frame[2] - frame[0]) * (frame[3] - frame[1])
            ):
                return rows
            front = min(front, j)
    if pos > front:
        return rows
    new = []
    rule = (
        "paired apertures separated by a vertical post"
        if post
        else "bright aperture with an upright and sill"
    )
    for role, form, box in pieces:
        attr = {"role": role, "form": form}
        if new:
            attr["parent"] = pos
        detail = {
            "method": "RGB rules",
            "rule": rule,
            "inferred_role": role,
            "uncertain": True,
            "margin": float(score),
        }
        new.append((attr, _rect(box) / (w, h) * size, detail if trace else rule))
    out = [
        (
            {**a, "parent": a["parent"] + len(new)}
            if a.get("parent", -1) >= pos
            else a,
            q,
            t,
        )
        for a, q, t in rows
    ]
    out[pos:pos] = new
    return out
