"""Adjacent shelf segments with offset runs of independently measured spines.

Two recesses, a variety of spine profiles and a common bottom edge are
required before searching for individual volumes. The supporting row need
not be directly above the target. No count or pitch is extrapolated.
"""

from itertools import pairwise

import numpy as np

from . import spine_shape, volume_shape


def _evidence(g, row):
    _score, cx, foot, length = row
    x, y, h = map(int, (cx, foot, length))
    band = g[y - h + 1 : y + 1, x - 9 : x + 9]
    dx = np.diff(band, axis=1)
    profile = dx.mean(0)
    mag = abs(profile)
    turns = spine_shape._changes(profile)
    seams = ((dx * np.sign(profile) > 6).mean(0) > 0.55).sum()
    if turns < 4 or seams < 8 or mag.mean() < 0.65 * (abs(dx).mean() + 1):
        return
    # Narrow, persistent, nonperiodic edges with some interior markings.
    periodic = max(profile[i:] @ profile[:-i] for i in range(2, 9)) / (1 + mag @ mag)
    dy = abs(np.diff(band, axis=0))
    ratio = mag.clip(0, 30).mean() / (dy.clip(0, 35).mean() + 1)
    if periodic > 0.47 or ratio < 1.15 or not 3 < dy.mean() < 22:
        return
    cuts = np.diff(g[y - 2 : y + 5, x - 9 : x + 9], axis=0)
    k = abs(cuts.mean(1)).argmax()
    step = cuts[k].mean()
    support = (cuts[k] * np.sign(step) > 5).mean()
    plank = abs(np.diff(g[y + 1 : y + 5, x - 9 : x + 9], axis=1)).mean(1).min()
    # Compare the band to its own recess. Absolute brightness does not
    # determine whether a row is part of a shelf.
    recess = g[max(0, y - h - 4) : y - h + 2, x - 9 : x + 9]
    relief = band.mean() - recess.mean(1).min()
    spread = band.mean(0).std()
    if abs(step) < 16 or support < 0.58 or plank > 16 or relief < 7 or spread < 14:
        return
    return (x, y, h, turns, seams, step, periodic, relief, relief / spread)


def _pairs(g, seeds):
    rows = [r for r in seeds if r[0] > 12]
    if len(rows) < 2:
        return
    earlier = []
    for row in rows:
        rec = _evidence(g, row)
        if rec is None:
            continue
        x, y, h, turns, seams, step, period, relief, depth = rec
        for a, b, c, t, n, s, p, r, d in earlier:
            if (
                abs(x - a) > 20
                or not h + 2 <= y - b <= 2.8 * h + 4
                or max(c, h) > 2 * min(c, h)
            ):
                continue
            if step >= 0 or turns + t < 10 or seams + n < 21 or period + p > 0.65:
                continue
            # A neighboring bright shelf lip is useful only when both
            # sections independently exhibit dense, irregular spine edges.
            if s > 0:
                if min(turns, t) < 8 or turns + t < 18 or min(relief, r) < 17:
                    continue
            elif relief + r <= 48 or depth + d <= 1.7:
                continue
            # Repeated identical openings in an architectural grid have
            # the same vertical edge profile. Check the span of both peaks.
            lo, hi = min(x, a) - 9, max(x, a) + 9
            first = np.diff(g[b - c + 1 : b + 1, lo:hi].mean(0))
            second = np.diff(g[y - h + 1 : y + 1, lo:hi].mean(0))
            if abs(first @ second) > 0.8 * np.linalg.norm(first) * np.linalg.norm(
                second
            ):
                continue
            if seams >= 10:
                yield x, y, h
            if s < 0 and n >= 10:
                yield a, b, c
        earlier.append(rec)


def _spines(g, x, y, h):
    # Track each observed pair of opposed seams and measure upper and
    # lower ends independently. A shelf may hold books of varying height.
    left = max(0, x - 14)
    strip = g[:, left : x + 14]
    dx = np.diff(strip[y - h + 1 : y + 1], axis=1)
    for (lo, a), (hi, b) in pairwise(volume_shape._seams(dx)):
        width = hi - lo
        if not 1.55 <= width < 0.55 * h or a * b >= 0:
            continue
        profile = strip[:, round(lo) : round(hi)].mean(1)
        gradient = abs(np.diff(profile))
        start = max(0, y - h - h // 2)
        top = start + 1 + gradient[start : y - h + 3].argmax()
        bottom = y - 2 + gradient[y - 3 : y + 3].argmax()
        if top < 3 or not max(8, 2.6 * width) <= bottom - top < 10.5 * width:
            continue
        score = float(min(abs(a), abs(b), gradient[top - 1], gradient[bottom - 1]))
        if score < 16:
            continue
        # Both end cuts must interrupt the same vertical strip.
        top_step = profile[top : top + 2].mean() - profile[top - 2 : top].mean()
        foot_step = (
            profile[bottom - 2 : bottom].mean() - profile[bottom : bottom + 2].mean()
        )
        if min(top_step, foot_step) < 18:
            continue
        sl = volume_shape._lean(strip, lo, a, top, bottom)
        sr = volume_shape._lean(strip, hi, b, top, bottom)
        if sl is None or sr is None or abs(sl - sr) > 1.25:
            continue
        lean = (sl + sr) * 0.25
        edge = np.array(
            [
                [lo - lean, top],
                [hi - lean, top],
                [hi + lean, bottom],
                [lo + lean, bottom],
            ]
        )
        edge[:, 0] += left
        yield score, edge


def _propose(g, seeds, prior=None):
    bands = sorted(set(_pairs(g, seeds)))
    if not bands:
        return
    if prior is None:
        prior = [parts[0][1] for _, parts in volume_shape._volumes(g, seeds)]
    used = []
    for x, y, h in bands:
        # Retain the existing segmentation when it resolved the same segment.
        if any(abs(v[:, 0].mean() - x) < 13 and abs(v[2, 1] - y) <= 4 for v in prior):
            continue
        fits = list(_spines(g, x, y, h))
        for score, q in fits:
            if score < 18 or not any(
                abs(q[:, 0].mean() - w[:, 0].mean()) < 10
                and abs(q[2, 1] - w[2, 1]) <= 2
                for _, w in fits
                if q is not w
            ):
                continue
            if any(np.linalg.norm(q.mean(0) - v.mean(0)) < 1.6 for v in prior + used):
                continue
            used.append(q)
            yield score, [("book", q.clip(0, g.shape[::-1]))]


def propose(gray):
    """Yield additional single-book polygons in the unpadded 160-pixel frame."""
    if min(gray.shape) < 24:
        return
    g = gray.astype("f")
    yield from _propose(g, spine_shape._regions(g))


def combined(gray):
    """Share the row search with the existing individual-book detector."""
    if min(gray.shape) < 24:
        return
    g = gray.astype("f")
    seeds = spine_shape._regions(g)
    prior = []
    for score, parts in volume_shape._volumes(g, seeds):
        prior.append(parts[0][1])
        yield score, parts
    yield from _propose(g, seeds, prior)
