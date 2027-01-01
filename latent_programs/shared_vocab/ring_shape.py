"""Paired ring pastries measured in the unpadded 160 px grayscale frame.

A dark spot needs a surrounding ridge on all sides, a second descent beyond
the ridge and support from another ring of the same scale. The space between
facing rims is tested separately to reject two depressions on a single surface.
"""

import cv2 as cv
import numpy as np

_ANGLES = np.arange(24) * np.pi / 12
_UNIT = np.stack((np.cos(_ANGLES), np.sin(_ANGLES)), axis=1).astype("f")
_RAYS = np.arange(14, dtype="f")[:, None, None] * _UNIT[None, :, :] / 10


def _centers(g):
    """Compare a potential opening with its surroundings at several radii."""
    h, w = g.shape
    guesses = []
    for r in (9, 12, 16, 21, 28, 36, 46):
        if r >= 0.53 * min(h, w):
            break

        def box(scale, r=r):
            k = 2 * round(r * scale) + 1
            return cv.blur(g, (k, k))

        diff = cv.subtract(box(0.58), box(0.16))
        size = int(r * 0.44) * 2 + 1
        ok = (diff >= 18) & (diff == cv.dilate(diff, np.ones((size, size), "u1")))
        y, x = np.nonzero(ok)
        valid = (
            (x > 0.62 * r) & (x < w - 0.62 * r) & (y > 0.62 * r) & (y < h - 0.62 * r)
        )
        x, y = x[valid], y[valid]
        if not len(x):
            continue
        j = np.argsort(diff[y, x])[-50:]
        guesses.append(np.stack((x[j], y[j], np.full(len(j), r)), axis=1))
    if guesses:
        return np.vstack(guesses).astype("f")


def _sample(g, a):
    z = a[:, None, None, :2] + a[:, None, None, 2:] * _RAYS
    return (
        cv.remap(
            g,
            z.reshape(-1, 24, 2),
            None,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        .reshape(z.shape[:-1])
        .astype("f")
    )


def _gap(g, a, b):
    """Median depth of the trough between the two facing rims."""
    x, y, r = a
    xx, yy, rr = b
    d = np.hypot(x - xx, y - yy)
    t = np.arange(-5, 6)[:, None] * min(r, rr) / 11
    h = np.linspace(0.0, 1.0, 21)
    X = x + (xx - x) * h + (yy - y) * t / d
    Y = y + (yy - y) * h - (xx - x) * t / d
    q = cv.remap(
        g, X.astype("f"), Y.astype("f"), cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
    ).astype("f")
    ridge = np.minimum(q[:, 4:9].max(1), q[:, -9:-4].max(1))
    return np.median(ridge - q[:, 8:13].min(1))


def _annulus(a, q, level):
    """Trace the outer edge and return via the opening with a narrow seam.

    The latent supports a single simple path of at most twelve vertices per
    object. A six-sided outside and a reversed diamond leave the center open.
    """
    x, y, r = a
    crossing = np.argmax(q[:8] > level, axis=0)
    radii = np.where(crossing > 0, crossing - 0.5, 5) * 0.1
    # Orient the seam along the long axis of the opening.
    axis = np.argmax(radii[:12] + radii[12:])
    t = _ANGLES[axis]
    outer = np.linspace(0.035, 2 * np.pi - 0.035, 7) + t
    inner = np.linspace(2 * np.pi - 0.035, 0.035, 5) + t
    axes = (axis + np.arange(0, -25, -6)) % 24
    width = np.median(radii[(axes[:, None] + np.arange(-1, 2)) % 24], axis=1)
    angle = np.r_[outer, inner]
    size = r * np.r_[np.full(7, 1.06), np.clip(1.17 * width, 0.17, 0.5)]
    return np.stack((x + size * np.cos(angle), y + size * np.sin(angle)), axis=1)


def propose(gray):
    """Yield one score and one editable donut outline per supported ring."""
    a = _centers(gray)
    if a is None or len(a) < 2:
        return
    q = _sample(gray, a)
    x, y, r = a.T
    hole = q[:, :3].mean(1)
    skin = q[:, 5:9].mean(1)
    core = hole.mean(1)
    light = skin.mean(1)
    d = light - core
    dip = skin - q[:, 11:14].mean(1)
    fall = (dip > 8).mean(1)
    smooth = q[:, 4:9].std(1).mean(1)
    spread = skin.std(1)
    inside = q[:, 3:5].mean((1, 2)) - core
    outside = q[:, 8:10].mean((1, 2)) - core
    # The rise needs to occupy most spokes, not just a light arc. A
    # consistently lit rim can still be partly obscured at the outer edge.
    valid = (
        (d > 30)
        & ((skin - hole > 10).mean(1) > 0.92)
        & (fall > 0.55)
        & (smooth < 0.28 * d)
        & (spread < 0.24 * d)
        & (dip.mean(1) > 0.16 * d)
        & (inside < d * 0.83)
        & (outside > d * 0.57)
        & (core < 0.64 * d)
    )
    j = np.flatnonzero(valid)
    if len(j) < 2:
        return

    def gap(t):
        return abs(t[j, None] - t[j])

    dist = np.hypot(gap(x), gap(y)) / (r[j, None] + r[j])
    same = (gap(r) == 0) & (gap(light) < 34) & (gap(core) < 34)
    ii, jj = np.where(np.triu((dist > 0.84) & (dist < 1.24) & same, 1))
    keep = set()
    for u, v in zip(j[ii], j[jj]):
        if _gap(gray, a[u], a[v]) > 0.32 * min(d[u], d[v]):
            keep.update((u, v))
    if not keep:
        return
    # Other members can be foreshortened or overlapped, but each still
    # requires its own measured center, ridge and outer descent.
    h, w = gray.shape
    complete = (x >= r) & (x < w - r) & (y >= r) & (y < h - r)
    extra = (
        complete
        & (d > 30)
        & ((skin - hole > 10).mean(1) > 0.92)
        & (fall > 0.58)
        & (smooth < 0.32 * d)
        & (spread < 0.36 * d)
        & (dip.mean(1) > 0.13 * d)
        & (inside < d * 0.88)
        & (outside > d * 0.56)
        & (core < 1.05 * d)
    )
    supported = keep.copy()
    for k in keep:
        distance = np.hypot(x - x[k], y - y[k]) / (r + r[k])
        nearby = (
            (distance > 0.7)
            & (distance < 2.4)
            & (r > 0.7 * r[k])
            & (r < 1.4 * r[k])
            & (abs(light - light[k]) < 27)
        )
        supported.update(np.flatnonzero(extra & nearby))
    chosen = []
    quality = fall - spread / np.maximum(d, 1)
    for k in sorted(supported, key=lambda k: (k in keep, quality[k]), reverse=True):
        if any(
            np.hypot(x[k] - x[b], y[k] - y[b]) < 0.7 * (r[b] + r[k]) for b in chosen
        ):
            continue
        chosen.append(k)
    # Source spans and the editable layer use last-painted ownership. Keep
    # the strongly supported pair visible in front of overlapping neighbors.
    for k in reversed(chosen):
        poly = _annulus(a[k], q[k], core[k] + 0.45 * d[k])
        poly = np.clip(poly, [0, 0], gray.shape[::-1])
        score = float(0.66 + 0.12 * (k in keep) + 0.14 * quality[k])
        yield score, [("donut", poly)]
