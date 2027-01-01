"""Look for multiple rows of structurally distinct spines on aligned shelves.

At thumbnail scale the individual boundaries are underresolved. Each result
marks only an observed group. Never infer a count or interpolate missing rows.
"""

import cv2 as cv
import numpy as np


def _regions(gray):
    g = gray
    dx = np.abs(np.diff(g, axis=1, prepend=g[:, :1]))
    dy = np.abs(np.diff(g, axis=0, prepend=g[:1, :]))
    # x changes across spines. y changes in correspondence to the board at their base.
    lengths = [8, 12, 17, 24]
    xx = cv.blur(np.minimum(dx, 48), (18, 3))
    yy = cv.blur(np.minimum(dy, 48), (18, 3))
    levels = []
    for h in lengths:
        w = max(18, int(1.6 * h))
        up = cv.blur(g, (1, h), anchor=(0, h - 1))
        drv = np.abs(np.diff(up, axis=1, prepend=up[:, :1]))
        corr = cv.blur(np.minimum(drv, 35), (w, 1))
        n = cv.blur(np.minimum(drv, 15), (w, 1))
        internal = cv.blur(yy, (w, h), anchor=(w // 2, h - 1))
        f = cv.blur(np.minimum(abs(up - cv.blur(up, (7, 1))), 28), (w, 1))
        base = 0.5 * (corr + f) * n / (internal + 8)
        hor = cv.blur(np.minimum(dy, 70), (w, 1))
        shelf = cv.dilate(hor, np.ones((4, 1), "u1"), anchor=(0, 0))
        shelf = np.roll(shelf, -1, axis=0)
        tv = cv.blur(xx, (w, 1))
        low = cv.erode(tv, np.ones((5, 1), "u1"), anchor=(0, 0))
        br = np.roll(low, -1, axis=0)
        br2 = np.roll(low, h + 4, axis=0)
        ref = cv.blur(tv, (1, h), anchor=(0, h - 1))
        m = (
            np.sqrt(base)
            * (shelf / (5 + internal)).clip(0, 3)
            * (ref / (7 + br)).clip(0, 3)
            * (ref / (6 + br2)).clip(0, 3)
        )
        m[:h, :] = 0
        m[-5:, :] = 0
        m[:, : w // 2] = 0
        m[:, -w // 2 :] = 0
        levels.append(m)
    s = np.maximum.reduce(levels)
    y, x = np.where((s > 7) & (s == cv.dilate(s, np.ones((7, 23), "u1"))))
    if not len(x):
        return []
    idx = np.stack([a[y, x] for a in levels]).argmax(0)
    return np.stack((s[y, x], x, y, np.array(lengths)[idx]), axis=1).tolist()


def _triples(regions):
    """Find vertically stacked rows with room between spines for a shelf."""
    rows = [(int(x), int(y), int(h)) for _, x, y, h in regions]
    for i, (x, y, h) in enumerate(rows):
        for j, (u, v, z) in enumerate(rows[:i]):
            if abs(x - u) > 12 or not h <= y - v <= h * 2 + 6:
                continue
            for t, w, r in rows[:j]:
                if max(abs(x - t), abs(u - t)) > 13 or not z <= v - w <= z * 2 + 6:
                    continue
                if min(y - v, v - w) < 0.55 * max(y - v, v - w):
                    continue
                yield (x, y, h), (u, v, z), (t, w, r)


def _changes(p):
    return ((p[1:] * p[:-1] < 0) & (np.maximum(abs(p[1:]), abs(p[:-1])) > 8)).sum()


def _measure(g, x, y, h, center):
    band = g[y - h + 1 : y + 1, x - 9 : x + 9]
    dx = np.diff(band, axis=1)
    p = dx.mean(0)
    q = abs(p)
    vertical = abs(np.diff(band, axis=0)).clip(0, 35).mean()
    variation = q.clip(0, 30).mean() / (vertical + 1)
    persistence = q.mean() / (np.abs(dx).mean() + 1)
    changes = _changes(p)
    if variation < 0.9 or persistence < 0.45 or changes < 3 or vertical < 3:
        return None
    periodic = max(np.dot(p[i:], p[:-i]) for i in range(2, 9)) / (
        np.sum(q * q) * 0.5 + 0.1
    )

    # A broad, coherent step at the foot, with a smooth plank below it.
    window = g[y - 1 : y + 5, x - 9 : x + 9]
    grad = np.diff(window, axis=0)
    sm = grad.mean(1)
    k = abs(sm).argmax()
    flat = np.abs(np.diff(window[2:], axis=1)).mean(1).min()
    support = (grad[k] * np.sign(sm[k]) > 5).mean()
    if support < 0.6:
        return None

    # Compare gradients at the same horizontal position across all shelves.
    shared = g[y - h + 1 : y + 1, center - 9 : center + 9]
    profile = np.diff(shared.mean(0))
    above = g[max(0, y - h - 5) : y - h + 1, center - 9 : center + 9]
    shadow = shared.mean() - above.mean(1).min()
    if shadow < -15 or np.ptp(profile) < 1:
        return None
    return profile, [
        variation,
        persistence,
        changes,
        periodic,
        sm[k],
        flat,
        support,
        _changes(profile),
        shadow,
    ]


def _fit(g, triple):
    center = round(sum(r[0] for r in triple) / 3)
    profiles = []
    features = []
    for xyh in triple:
        measurement = _measure(g, *xyh, center)
        if measurement is None:
            return 0
        profile, f = measurement
        features.append(f)
        profiles.append(profile)
    v, p, turns, periodic, edge, flat, support, common, shadow = np.array(features).T
    if (
        min(turns.mean(), common.mean()) < 4
        or periodic.mean() > 0.75
        or flat.mean() > 10
        or support.mean() < 0.72
    ):
        return 0
    if v.mean() < 1.5:
        return 0
    # A shelf lip can have two opposite edges. Accept opposite signs only
    # when each row has an independently visible recess above taller spines.
    if abs(np.sign(edge).sum()) < 3 and (
        min(r[2] for r in triple) < 12 or shadow.min() < 32
    ):
        return 0
    if np.max(abs(np.corrcoef(profiles) - np.eye(3))) > 0.55:
        return 0
    return float((support.mean() + p.mean()) / 2)


def _extend(g, x, y, h):
    """Walk along the measured shelf as long as the spine texture continues.

    Insist on repeated nonperiodic edges inside every adjoining window.
    Dense persistent boundaries can continue across a slanted shelf lip.
    """
    band = g[y - h + 1 : y + 1]
    dx = np.diff(band, axis=1)
    p = dx.mean(0)
    vertical = abs(np.diff(band, axis=0)).clip(0, 35).mean(0)
    shelf = g[y - 1 : y + 5]
    lower = np.diff(shelf, axis=0)
    at = lower[:, x - 9 : x + 9].mean(1)
    k = abs(at).argmax()
    edge = np.sign(at[k]) * lower[max(0, k - 1) : k + 2]

    def valid(center):
        a, b = center - 5, center + 5
        d = p[a : b - 1]
        n = abs(d)
        turns = _changes(d)
        tv = n.clip(0, 30).mean()
        vert = vertical[a:b].mean()
        persistence = n.mean() / (np.abs(dx[:, a : b - 1]).mean() + 1)
        base = (edge[:, a:b] > 5).mean(1).max()
        periodic = max(np.dot(d[i:], d[:-i]) for i in range(2, 6)) / (np.dot(d, d) + 1)
        texture = (
            turns >= 3 and tv > 2 * vert and persistence > 0.76 and (n > 8).sum() >= 7
        )
        return (
            turns >= 2
            and tv >= 10
            and tv > 1.05 * vert
            and persistence > 0.46
            and (base >= 0.70 or texture)
            and periodic < 0.60
            and (n > 8).sum() >= 5
        )

    bounds = []
    for direction in (-1, 1):
        bound = x + direction * 9
        for delta in range(9, g.shape[1]):
            center = x + delta * direction
            if center < 5 or center + 5 > g.shape[1]:
                break
            if not valid(center):
                break
            bound = center + direction
        bounds.append(bound)
    return bounds


def _groups(g, regions):
    fits = []
    for triple in _triples(regions):
        score = _fit(g, triple)
        if score:
            fits.extend((score, r) for r in triple)
    seen = []
    for score, (x, y, h) in sorted(fits, reverse=True):
        if any(abs(x - u) < 13 and abs(y - v) < min(h, z) for u, v, z in seen):
            continue
        seen.append((x, y, h))
        a, b = _extend(g, x, y, h)
        outline = np.array(
            [(a, y - h + 1), (b, y - h + 1), (b, y + 1), (a, y + 1)],
            dtype=float,
        )
        yield score, [("book_group", outline)]


def propose(gray):
    """Emit independent measured row segments in working image coordinates."""
    if min(gray.shape) < 24:
        return
    g = gray.astype("f")
    yield from _groups(g, _regions(g))
