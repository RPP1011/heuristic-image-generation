"""Recover rows of rounded, slatted wooden chairs using independent geometric evidence.

A line of arches by itself occurs on trains and buildings. Each candidate
must also have a rack of narrow slats, a transverse seat and two bilateral
supports. Every emitted chair is measured on its own patch.
"""

from functools import lru_cache

import cv2 as cv
import numpy as np

DIP = 0.42


@lru_cache(None)
def crest():
    a = DIP
    # Corners descend to a fixed rail level, vertices connected by quarter ellipses
    t = np.linspace(-np.pi / 2, np.pi / 2, 31)
    u = np.sin(t) * 0.5
    v = a * (1 - np.cos(t))
    # unit normal
    nx = np.sin(t) * a
    ny = -0.5 * np.cos(t)
    norm = np.hypot(nx, ny)
    nx /= norm
    ny /= norm
    return u, v, nx, ny


@lru_cache(None)
def kernel(size):
    a = DIP
    dx, dy, nx, ny = crest()
    x = dx * size + size / 2 + 1
    y = dy * size + 1
    out = np.zeros((round(a * size) + 3, size + 3, 3), "f")
    for j in [0, 1]:
        for k in [0, 1]:
            w = (1 - abs(x - (np.floor(x) + j))) * (1 - abs(y - (np.floor(y) + k)))
            for m, val in enumerate([nx**2 - ny**2, 2 * nx * ny, np.ones_like(nx)]):
                np.add.at(
                    out[:, :, m],
                    ((np.floor(y) + k).astype(int), (np.floor(x) + j).astype(int)),
                    w * val / len(x),
                )
    return out


def field(g):
    """Bounded double-angle gradient field so light and dark rims vote alike."""
    gx = cv.Sobel(g, cv.CV_32F, 1, 0, ksize=1)
    gy = cv.Sobel(g, cv.CV_32F, 0, 1, ksize=1)
    den = gx**2 + gy**2 + 14**2
    return np.stack(
        [(gx**2 - gy**2) / den, 2 * gx * gy / den, (gx**2 + gy**2) / den], 2
    )


def peaks(g, f):
    """Locate candidate arches before testing their individual parts."""
    for size in [14, 18, 22, 27, 34, 44]:
        if min(g.shape) < size + 4:
            continue
        k = kernel(size)
        s = cv.matchTemplate(f, k, cv.TM_CCORR)
        ok = (s == cv.dilate(s, np.ones((5, 5), "u1"))) & (s > 1.15)
        y, x = np.where(ok)
        for u, v in zip(x, y):
            yield [u + size / 2 + 1, v + 1, size]


def sample(g, x, y):
    x, y = np.broadcast_arrays(x, y)
    return cv.remap(
        g, x.astype("f"), y.astype("f"), cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
    )


def features(g, f, raw):
    x, y, w = raw.T[:, :, None]
    u, v, nx, ny = crest()
    P = [
        sample(g, x + u * w + off * nx, y + v * w + off * ny)
        for off in [-3, -2, -1, 0, 1, 2, 3]
    ]
    p = np.stack(P).astype("f")
    slopes = p[2:] - p[:-2]
    up = np.where(np.abs(slopes) > 10, np.sign(slopes), 0)
    uniform = abs(up.mean(2)).max(0)
    ridge = p[3] - 0.5 * (p[1] + p[5])
    dark = abs((np.sign(ridge) * (abs(ridge) > 6)).mean(1))
    vals = (abs(slopes[1:4]).max(0) > 12).mean(1)
    # symmetry of comparison around crest flanks and outside upper arc gradient
    masks = []
    for e in [-0.8, 0, 0.8]:
        vec = sample(f, x + u * w + e * nx, y + v * w + e * ny)
        masks.append(vec[:, :, 0] * (nx**2 - ny**2) + vec[:, :, 1] * (2 * nx * ny))
    v = np.stack(masks).max(0)
    ends = np.minimum((v[:, :9] > 0.31).mean(1), (v[:, -9:] > 0.31).mean(1))
    return np.column_stack([uniform, dark, vals, v.mean(1), ends])


def find(g):
    f = field(g)
    m = np.array(list(peaks(g, f)))
    if len(m) < 3:
        return []
    m = m[(m[:, 1] > 0.15 * len(g)) & (m[:, 1] + 1.7 * m[:, 2] <= len(g))]
    if len(m) < 3:
        return []
    f = features(g, f, m)
    t = f[:, 0] * 0.54 + f[:, 1] * 0.35 + f[:, 2] * 0.35 + f[:, 3] + f[:, 4] * 0.8
    ix = np.flatnonzero(
        (f[:, 0] > 0.55)
        & (f[:, 2] > 0.76)
        & (f[:, 3] > 0.54)
        & (f[:, 4] > 0.5)
        & (t > 1.92)
    )
    return np.column_stack([m, t])[ix]


def triples(m):
    """Chains of similar width, pitch and slope, in left-to-right order."""

    if len(m) < 3:
        return []
    x, y, w, z = m.T
    size = np.sqrt(w[:, None] * w)
    dx = (x[None, :] - x[:, None]) / size
    dy = (y[None, :] - y[:, None]) / size
    side = (
        (dx > 0.86)
        & (dx < 1.72)
        & (abs(dy) < 0.25)
        & (abs(np.log(w[:, None] / w)) < 0.31)
    )
    j, k = np.where(side)
    if not len(j):
        return []
    pairs = np.where(side[k])
    if not len(pairs[0]):
        return []
    left = j[pairs[0]]
    right = pairs[1]
    middle = k[pairs[0]]
    err = abs(dy[left, middle] - dy[middle, right])
    shift = abs(dx[left, middle] - dx[middle, right])
    ok = (err < 0.165) & (shift < 0.29)
    if not np.any(ok):
        return []
    ix = np.column_stack([left, middle, right])[ok]
    scores = z[ix].mean(1) - 0.4 * err[ok] - 0.28 * shift[ok]
    return [(scores[q], m[ix[q]]) for q in np.argsort(-scores)[:6]]


def lattice(g, x, y, w):
    # Detect slats by opposing luminance slopes coherent through multiple rows.
    x0 = round(x - 0.38 * w)
    x1 = round(x + 0.38 * w) + 1
    y0 = int(y + 0.7 * w)
    y1 = int(y + 0.94 * w) + 1
    v = np.diff(g[y0:y1, x0:x1].astype("f"), axis=1)
    z = v.mean(0)
    peaks = (z[:-1] * z[1:] < 0) & (abs(z[:-1]) > 4) & (abs(z[1:]) > 4)
    return peaks.sum() / len(peaks), abs(z).mean(), ((v * z) > 0).mean()


def support(g, x, y, w):
    # Center of a transverse ridge with uniform sign across the seat.
    y0 = int(y + 0.83 * w)
    y1 = round(y + 1.25 * w)
    x0 = round(x - 0.31 * w)
    x1 = round(x + 0.31 * w) + 1
    h = max(2, round(0.13 * w))
    a = g[y0 - h : y1 + h, x0:x1].astype("f")
    center = a[h:-h]
    z = center - 0.5 * (a[: len(center)] + a[2 * h :])
    ix = abs(z.mean(1)).argmax()
    strength = z[ix].mean()
    level = ix + y0
    polarity = np.sign(strength)
    coherence = (z[ix] * polarity > 6).mean()
    # Test for two narrow outward supports under seat, allowing moderate splay.
    end = min(level + 1.14 * w, len(g) - 1)
    fy = np.linspace(level + 0.15 * w, end, 16)
    xr = (
        np.arange(0.06, 0.48, 0.04)[:, None, None]
        + np.arange(0.03, 0.28, 0.04)[None, :, None] * (fy - level) / w
    )
    tx = x + np.array([-1, 1])[:, None, None] * w * xr.reshape(-1, 16)
    t = tx.reshape(-1, 16)
    outside = 0.138 * w
    left, center, right = [
        sample(g, t + off, fy).astype("f") for off in [-outside, 0, outside]
    ]

    ridge = center - 0.5 * (left + right)
    leg = (
        np.abs(np.clip(ridge, -25, 25).mean(1)) / 25
        + 0.6 * np.abs((np.sign(ridge) * (abs(ridge) > 6)).mean(1))
    ).reshape(2, -1)
    # The legs have to meet the same seat, with approximately paired widths.
    gap = (tx[1, None, :, 0] - tx[0, :, None, 0]) / w
    feet = (tx[1, None, :, -1] - tx[0, :, None, -1]) / w
    selection = (
        leg[0, :, None]
        + leg[1, None, :]
        - 1.85 * abs(gap - 0.49)
        - 0.72 * abs(feet - 0.82)
    )
    ii = np.unravel_index(selection.argmax(), selection.shape)
    score = leg[np.arange(2), ii]
    return [level, abs(strength), coherence, *score], tx[np.arange(2), ii], fy


def outline(x, y, w, level, legs, fy):
    u, v, *_ = crest()
    arc = np.stack([x + w * u[::5], y + w * v[::5]], 1)
    back = np.vstack(
        [
            arc,
            [x + 0.43 * w, level - 0.12 * w],
            [x + 0.28 * w, level],
            [x - 0.28 * w, level],
            [x - 0.43 * w, level - 0.12 * w],
        ]
    )
    seat = np.array(
        [
            [x - 0.46 * w, level - 0.09 * w],
            [x + 0.46 * w, level - 0.09 * w],
            [x + 0.38 * w, level + 0.09 * w],
            [x - 0.38 * w, level + 0.09 * w],
        ]
    )
    parts = [
        ("chair", np.vstack([arc, seat[2:]])),
        ("chair_back", back),
        ("seat", seat),
    ]
    for leg in legs:
        start = leg[0]
        end = leg[-1]
        r = 0.063 * w
        parts.append(
            (
                "chair_leg",
                np.array(
                    [
                        [start - r, level],
                        [start + r, level],
                        [end + r, fy[-1]],
                        [end - r, fy[-1]],
                    ]
                ),
            )
        )
    return parts


def assemble(g, m):
    seen = []
    for score, triplet in triples(m):
        if score < 2.14:
            continue
        w = max(triplet[:, 2])
        # The ribs can erode the outside of the backrest. Look for their extent
        # at the scale shared with their neighbors.
        found = []
        for r in triplet:
            x, y = r[:2]
            if y + 1.8 * w > len(g) or x < 0.5 * w or x + 0.5 * w >= g.shape[1]:
                break
            changes, energy, coherence = lattice(g, x, y, w)
            if changes < 0.4 or energy < 7 or coherence < 0.73:
                break
            # Distorted tops still leave a centered slat band. Only refine a
            # candidate after its own evidence passes the structural test.
            span = round(w * 0.11) if changes < 0.7 else 0
            offsets = [
                step
                for step in range(-span, span + 1)
                if 0.5 * w <= x + step < g.shape[1] - 0.5 * w
            ]
            if span:
                x += max(
                    offsets,
                    key=lambda step: (
                        lattice(g, x + step, y, w)[1] - 0.05 * energy * abs(step)
                    ),
                )
            seat, legs, fy = support(g, x, y, w)
            level, strength, continuity, left, right = seat
            if (
                strength < 8
                or continuity < 0.42
                or min(left, right) < 0.67
                or max(left, right) < 0.92
            ):
                break
            found.append((x, y, level, legs, fy))
        if len(found) < 3:
            continue
        if abs(found[0][2] + found[2][2] - 2 * found[1][2]) > 0.30 * w:
            continue
        for x, y, level, legs, fy in found:
            if any(np.hypot(x - u, y - v) < 0.55 * w for u, v in seen):
                continue
            seen.append((x, y))
            parts = outline(x, y, w, level, legs, fy)
            for _, poly in parts:
                np.clip(poly + 0.5, 0, g.shape[::-1], out=poly)
            yield float(score), parts


def propose(gray):
    """Yield score and a chair family in unpadded, camera-relative pixels."""
    yield from assemble(gray, find(gray))
