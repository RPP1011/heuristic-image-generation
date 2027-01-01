"""Measure curves and texture across projected circular surfaces."""

from functools import lru_cache

import cv2 as cv
import numpy as np


@lru_cache(None)
def kernels(radius, ratio):
    """Signed agreement of double angles is independent of edge polarity."""
    r = round(radius + 2)
    v, u = np.mgrid[-r : r + 1, -r : r + 1].astype("f")
    dist = np.hypot(u, v / ratio) - radius
    w = np.exp(-0.5 * (dist / 1.05) ** 2)
    w /= w.sum()
    theta = np.arctan2(v / (ratio * ratio), u)
    return w * np.cos(2 * theta), w * np.sin(2 * theta)


def peaks(g, limit=10):
    possible = []
    for step in (1, 1.52, 2.32, 3.54, 5.4):
        scale = 0.64 / step
        small = cv.resize(g, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
        dx = cv.Sobel(small, cv.CV_32F, 1, 0, ksize=3)
        dy = cv.Sobel(small, cv.CV_32F, 0, 1, ksize=3)
        mag = dx * dx + dy * dy + 85**2
        h = (dx * dx - dy * dy) / mag
        v = 2 * dx * dy / mag
        for r in (7, 8.65):
            d = r / scale
            if d > g.shape[1] * 0.68:
                break
            for k in (0.47, 0.65, 0.84, 1.0):
                if k * d > len(g) * 0.66:
                    continue
                a, b = kernels(r, k)
                val = cv.filter2D(
                    h, -1, a, borderType=cv.BORDER_CONSTANT
                ) + cv.filter2D(v, -1, b, borderType=cv.BORDER_CONSTANT)
                best = cv.dilate(val, np.ones((9, 9), "u1"))
                yy, xx = np.where((val == best) & (val > 0.093))
                for j in np.argsort(-val[yy, xx])[:4]:
                    u, t = xx[j], yy[j]
                    x = (u + 0.5) / scale - 0.5
                    y = (t + 0.5) / scale - 0.5
                    if (
                        min(x + 0.5, g.shape[1] - 0.5 - x) < 0.54 * d
                        or min(y + 0.5, len(g) - 0.5 - y) < 0.46 * k * d
                    ):
                        continue
                    possible.append((float(val[t, u]), x, y, d, k))
    keep = []
    for z in sorted(possible, reverse=True):
        _, x, y, r, k = z
        if any(
            (x - u) ** 2 + (y - t) ** 2 < (0.47 * max(r, d)) ** 2
            and min(r, d) > 0.57 * max(r, d)
            for _, u, t, d, _ in keep
        ):
            continue
        keep.append(z)
        if len(keep) == limit:
            break
    return keep


@lru_cache(None)
def angles():
    t = 2 * np.pi * np.arange(64) / 64
    return np.cos(t), np.sin(t)


def sample(g, params):
    x, y, r, k, t = [np.asarray(v)[:, None, None] for v in np.asarray(params).T]
    dx, dy = angles()
    a = r * np.arange(1, 50)[None, :, None] / 35
    z = np.stack((x + a * dx, y + a * (k * dy + t * dx)), axis=-1)
    return (
        cv.remap(
            g,
            z.reshape(-1, 64, 2).astype("f"),
            None,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        .reshape(len(params), -1, 64)
        .astype("f")
    )


def align(g, guesses):
    """Refine radius, eccentricity, center and slant against radial edges."""
    seed = np.asarray([[x, y, r, k, 0.0] for _, x, y, r, k in guesses])
    q = seed.copy()
    u, v = angles()
    basis = np.stack([u, v, u * u, v * v, u * v], axis=1)
    for _ in range(2):
        a = sample(g, q)
        edge = abs(a[:, 29:40] - a[:, 27:38])
        radii = np.arange(-6, 5) / 35
        weighted = np.minimum(edge, 75) * np.exp(-0.5 * (radii[:, None] / 0.096) ** 2)
        loc = radii[weighted.argmax(axis=1)]
        w = np.clip(weighted.max(1) / 45, 0, 1)
        b = basis.T * w[:, None]
        shift = np.linalg.solve(b @ basis + 1.25 * np.eye(5), b @ loc[..., None])[
            :, :, 0
        ]
        x, y, r, k, t = q.T
        dx, dy, dw, dh, dt = shift.T
        q = np.column_stack(
            [
                x + r * dx,
                y + r * k * dy,
                r * (1 + dw),
                k * (1 + dh) / (1 + dw),
                t + k * dt,
            ]
        )
        q[:, 3] = np.clip(q[:, 3], 0.32, 1.12)
        q[:, 4] = np.clip(q[:, 4], -0.3, 0.3)
    return q


def describe(g, guesses):
    q = align(g, guesses)
    a = sample(g, q)
    features = [
        np.array(guesses)[:, 0],
        q[:, 2],
        q[:, 3],
        abs(q[:, 4]),
        q[:, 2] / g.shape[1],
        q[:, 1] / len(g),
    ]

    def stats(z):
        features.extend(
            [
                z.mean(1),
                z.std(1),
                z.min(1),
                z.max(1),
                z[:, 4:29].mean(1),
                z[:, 36:61].mean(1),
            ]
        )

    for start, end in [(2, 20), (18, 27), (27, 32), (32, 37), (37, 42), (42, 49)]:
        z = a[:, start:end]
        dy = np.diff(z, axis=1)
        dx = z - np.roll(z, 1, axis=2)
        features.extend(
            [
                z.mean((1, 2)),
                z.std((1, 2)),
                z.mean(1).std(1),
                z.mean(2).std(1),
                z.std(1).mean(1),
                z.std(2).mean(1),
            ]
        )
        for t in (dy, dx):
            features.extend(
                [
                    abs(t).mean((1, 2)),
                    t.std((1, 2)),
                    (abs(t) > 15).mean((1, 2)),
                    (abs(t) > 40).mean((1, 2)),
                ]
            )
    for start, end in [(13, 24), (23, 30), (30, 35), (35, 42)]:
        z = a[:, start:end]
        stats(z.std(1))
        stats(z.mean(1) - a[:, 42:].mean(1))
        stats(np.max(z, 1) - np.min(z, 1))
    peak = a[:, 26:39].max(1)
    trough = a[:, 26:39].min(1)
    inner = a[:, 15:25].mean(1)
    outer = a[:, 41:48].mean(1)
    for z in [
        peak - inner,
        peak - outer,
        trough - inner,
        trough - outer,
        np.minimum(peak - inner, peak - outer),
        np.minimum(inner - trough, outer - trough),
    ]:
        stats(z)
    for start, end in [(24, 32), (31, 38), (36, 44)]:
        delta = a[:, start:end] - a[:, start + 2 : end + 2]
        for d in (delta, -delta):
            stats(d.max(1))
            z = np.clip(d, -35, 35).mean(2)
            features.extend([z.mean(1), z.std(1), z.min(1), z.max(1)])
    return q, np.column_stack(features).astype("f").astype(float)


def broad(g):
    """Retain image-scale curves where small high-contrast circles dominate."""
    seeds = peaks(g, limit=24)
    h, w = g.shape
    new = []
    # Search again at sizes appropriate to an object truncated by the frame.
    # These seeds still have to align to observed radial transitions.
    for fx, fy, r, k in [
        (0.5, 0.5, 0.52, 0.87),
        (0.5, 0.58, 0.44, 0.67),
        (0.5, 0.7, 0.43, 0.52),
        (0.5, 0.46, 0.32, 0.86),
        (0.33, 0.55, 0.33, 0.69),
        (0.67, 0.55, 0.33, 0.69),
        (0.5, 0.5, 0.71, 0.85),
    ]:
        new.append((0.05, fx * w - 0.5, fy * h - 0.5, r * w, min(k, h / (2 * r * w))))
    return seeds + new


def check(g, q):
    """A crust-shaped perimeter with fine texture across all angular sectors."""
    phi = 2 * np.pi * np.arange(384) / 384
    x, y, r, k, t = q
    dx = np.cos(phi)
    dy = k * np.sin(phi) + t * dx
    s = np.arange(1, 123)[:, None] * r / 96
    p = cv.remap(
        g,
        (x + s * dx).astype("f"),
        (y + s * dy).astype("f"),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    ).astype("f")
    # Agreement of signed normal directions within ten degrees along the rim.
    z = p[80:110]
    rad = p[83:113] - p[77:107]
    tan = np.roll(z, 3, 1) - np.roll(z, -3, 1)
    norm = rad * abs(rad) / (rad * rad + tan * tan + 22**2)
    arcs = (abs(cv.blur(norm, (11, 3))) > 0.25).mean()
    # Short-range orientation coherence and variation of texture between slices.
    z = p[28:72]
    tan = np.roll(z, 1, 1) - np.roll(z, -1, 1)
    rad = p[29:73] - p[27:71]

    def box(a):
        return cv.blur(a, (11, 11))

    coherence = (
        (abs(box(tan * tan - rad * rad)) + abs(box(2 * tan * rad)))
        / (box(tan * tan + rad * rad) + 100)
    ).mean()
    sides = (
        np.hypot(np.roll(z, 9, 1) - np.roll(z, -9, 1), p[37:81] - p[19:63])
        .reshape(44, 12, 32)
        .mean((0, 2))
    )
    if arcs < 0.02 or sides.mean() < 5:
        return -np.inf
    variation = sides.std() / (sides.mean() + 0.1)
    return 4 * (arcs - 0.33) - 5 * (coherence - 0.57) - 4 * (variation - 0.22)


def structure(rgb, q):
    """Compare texture inside and outside the rim, relative to the dish's own color axis."""
    z = np.stack([sample(v, [q])[0] for v in rgb.transpose(2, 0, 1)], -1)
    chroma = z - z.mean(2, keepdims=True)
    a = z.mean(2)
    var = np.linalg.norm(chroma, axis=2)
    base = np.median(chroma[10:30], axis=(0, 1))
    axis = base / (np.linalg.norm(base) + 2)
    proj = chroma @ axis
    sim = proj / (var + 5)
    out = []
    for band in [a, sim * 50, proj, var, np.linalg.norm(chroma - base, axis=2)]:
        for part in [band[4:24], band[24:34], band[34:42], band[42:]]:
            u = part.mean(0)
            dx = abs(part - np.roll(part, 1, axis=1))
            dy = abs(np.diff(part, axis=0))
            out.extend(
                [
                    part.mean(),
                    part.std(),
                    np.std(u),
                    np.std(part.mean(1)),
                    np.std(part, axis=0).mean(),
                    np.median(part),
                    dx.mean(),
                    dx.std(),
                    dy.mean(),
                    dy.std(),
                    np.std(part.mean(1)) / (np.std(u) + 1),
                ]
            )
        for b, c in [
            (band[4:23], band[24:34]),
            (band[24:34], band[37:47]),
            (band[4:23], band[37:47]),
        ]:
            v = b.mean(0) - c.mean(0)
            out.extend(
                [
                    v.mean(),
                    abs(v).mean(),
                    (v > 10).mean(),
                    np.std(v),
                    np.std(b) / (np.std(c) + 1),
                ]
            )
    return np.array(out)
