"""Repeated chair backs at a common depth, using a 160-pixel gray frame.

One hypothesis tests through-openings under a T rail, the other a rolled
crest and recess ending against a shared smooth plane. Each back must have
direct support. The geometry is a schematic fit in local crest units.
"""

import cv2 as cv
import numpy as np


def ridges(g):
    """Horizontal contrast peaks with slope estimated from adjacent rows."""
    f = g.astype("f")
    dy = cv.Sobel(f, -1, 0, 1) / 8
    a = cv.blur(np.clip(dy, -65, 65), (7, 1))
    field = np.maximum(-a, np.minimum(a, -np.roll(a, -3, axis=0)) * 1.25)
    y, x = np.where((field >= cv.dilate(field, np.ones((4, 5), "u1"))) & (field > 12))
    keep = np.argsort(-field[y, x])[:85]
    x, y = x[keep], y[keep]
    good = (x > 5) & (x < f.shape[1] - 5) & (y > 2) & (y < len(g) - 8)
    x, y = x[good], y[good]
    if not len(x):
        return np.empty((0, 4))
    state = np.sign(a[y, x])
    dx = np.arange(-3, 4)
    b = dy[
        (y[:, None, None] + np.array([0, 1, -1])[:, None]).clip(0, len(g) - 1),
        x[:, None, None] + dx,
    ]
    weight = (b * state[:, None, None]).clip(0, 70)
    delta = (
        ((weight[:, 1] - weight[:, 2]) @ dx)
        * 1.5
        / np.maximum(weight.sum(1) @ (dx**2), 1)
    )
    return np.column_stack((x, y, state, delta.clip(-0.25, 0.25)))


def census(g, r):
    if not len(r):
        return []
    w = np.array([10, 13, 16, 20, 25, 31, 38])
    x, y, s, a = np.repeat(r, len(w), axis=0).T
    w = np.tile(w, len(r))
    q = (x > 0.5 * w) & (x < g.shape[1] - 0.5 * w) & (y + 0.6 * w < len(g))
    if not q.any():
        return []
    x, y, s, a, w = [t[q] for t in (x, y, s, a, w)]
    dx = np.arange(-6, 7) / 10
    dy = np.arange(-2, 11) / 10
    xx = w[:, None, None] * dx[None, None, :]
    yy = w[:, None, None] * dy[None, :, None]
    u = x[:, None, None] + xx - a[:, None, None] * yy * 0.6
    v = y[:, None, None] + yy + a[:, None, None] * xx
    samples = (
        cv.remap(
            g,
            u.reshape(len(x), -1).astype("f"),
            v.reshape(len(x), -1).astype("f"),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        .reshape(u.shape)
        .astype("f")
    )
    rel = samples * s[:, None, None]
    tops = rel[:, 3:5, 2:-2].mean(axis=1)
    up = rel[:, :2, 2:-2].mean(axis=1)
    cap = np.mean((tops - up).clip(-60, 100), axis=1)
    percent = np.mean((tops - up) > 12, axis=1)
    faces = rel[:, 5:10, 2:-2]
    left = faces[:, :, 1:3].mean(2)
    right = faces[:, :, -3:-1].mean(2)
    col = faces[:, :, 4]
    gap = ((np.minimum(col - left, col - right)).clip(-35, 70)).mean(1)
    rim = (
        (np.minimum(faces[:, :, 0] - left, faces[:, :, -1] - right))
        .clip(-35, 70)
        .mean(1)
    )
    hinge = (rel[:, 4:8, :][:, :, [1, -2]] - rel[:, 4:8, :][:, :, [0, -1]]).mean((1, 2))
    ind = np.column_stack([cap, percent, gap, rim, hinge])
    return np.column_stack([x, y, w, a, s, ind]), samples


def _slotted(gray, m, tiles):
    """Find a line of three independent tops with a pair of slots each."""
    x, y, w, angle, s, cap, pct, gap, rim, hinge = m.T
    ok = (
        (s < 0)
        & (gap > 13)
        & (cap > 24)
        & (pct > 0.68)
        & (hinge > 8)
        & (y > 0.2 * len(gray))
        & (y + 1.32 * w < len(gray))
    )
    if ok.sum() < 3:
        return []
    m = m[ok]
    tiles = tiles[ok]
    x, y, w, angle, s, cap, pct, gap, rim, hinge = m.T
    q = (
        0.2 * cap.clip(0, 60)
        + pct * 15
        + gap * 0.8
        + rim * 0.33
        + hinge.clip(-20, 50) * 0.23
    )
    dx = x - x[:, None]
    dy = y - y[:, None]
    d = np.sqrt(w * w[:, None])
    ok = (
        (abs(dy) < 0.28 * d)
        & (dx > 1.27 * d)
        & (dx < 2.25 * d)
        & (abs(w - w[:, None]) < 0.3 * d)
        & (abs(angle - angle[:, None]) < 0.2)
    )
    i, j = np.nonzero(ok)
    if not len(i):
        return []
    z = tiles[:, :11, 1:-1].reshape(len(m), -1)
    z = z - z.mean(1)[:, None]
    z = z / np.maximum(np.linalg.norm(z, axis=1)[:, None], 1)
    results = []
    for u, v in zip(i, j):
        for k in np.flatnonzero(ok[v]):
            if (
                abs(dx[u, v] - dx[v, k]) > 0.34 * d[u, v]
                or abs(dy[u, v] - dy[v, k]) > 0.20 * d[u, v]
            ):
                continue
            corr = [float(z[u] @ z[v]), float(z[v] @ z[k])]
            score = np.mean(q[[u, v, k]]) + np.mean(corr) * 40
            results.append((score, m[[u, v, k]], corr))
    return sorted(results, key=lambda q: -q[0])


def _rolls(m, t):
    """Top-to-interior relief and recessed area with a secondary raised lip."""
    x, y, w, a, s, cap, pct, *_ = m.T
    peak = t[:, 3:5, 2:-2].max(1)
    dip = t[:, 6:8, 2:-2].mean(1)
    wings = t[:, 3:5, :][:, :, [0, -1]].max(1)
    edge = peak.mean(1) - wings.mean(1)
    roll = peak.mean(1) - dip.mean(1)
    lip = t[:, 9:12, 3:-3].max(1).mean(1) - dip.mean(1)
    ok = (
        (s > 0)
        & (cap > 17)
        & (pct > 0.65)
        & (edge > 40)
        & (edge > 0.9 * roll)
        & (roll > 32)
        & (lip > 0.5 * roll)
    )
    if ok.sum() < 2:
        return []
    level = ((cap + edge + roll).clip(0, 260) + lip.clip(0, 60))[ok]
    z = np.column_stack([x, y, w, a, roll])[ok]
    tiles = t[ok]
    x, y, w, angle = z[:, :4].T
    dx = x - x[:, None]
    dy = y - y[:, None]
    d = np.sqrt(w * w[:, None])
    ok = (
        (abs(dy) < 0.85 * d)
        & (dx > 1.55 * d)
        & (dx < 2.85 * d)
        & (abs(w - w[:, None]) < 0.46 * d)
        & (abs(angle - angle[:, None]) < 0.19)
        & (abs(dy - (angle + angle[:, None]) * 0.5 * dx) < 0.35 * d)
    )
    i, j = np.nonzero(ok)
    if not len(i):
        return []
    u = tiles[:, 1:9, 1:-1].reshape(len(z), -1)
    u = u - u.mean(1)[:, None]
    u = u / np.maximum(np.linalg.norm(u, axis=1)[:, None], 1)
    corr = (u[i] * u[j]).sum(1)
    score = (
        np.minimum(level[i], level[j]) * 0.65
        + (level[i] + level[j]) * 0.175
        + 100 * corr
    )
    return [(score[t], z[[i[t], j[t]]], corr[t]) for t in np.argsort(-score)[:8]]


def plane(g, rows):
    x, y, w = rows[:, :3].T
    u, v = np.meshgrid(np.linspace(-0.25, 1.25, 31), np.linspace(1.05, 1.57, 8))
    a = x[0] + u * (x[1] - x[0])
    b = y[0] + u * (y[1] - y[0]) + v * (w[0] + u * (w[1] - w[0]))
    if b.max() >= len(g) or a.min() < 0 or a.max() >= g.shape[1]:
        return False
    samples = cv.remap(
        g.astype("f"),
        a.astype("f"),
        b.astype("f"),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    )
    # Require the putative foreground surface to be smoother than each roll.
    strength = rows[:, 4].min()
    return (
        np.std(samples) < 0.2 * strength
        and max(np.abs(np.diff(samples, axis=k)).mean() for k in [0, 1])
        < 0.08 * strength
    )


def _support(gray, back):
    """Check that the darker posts still flank an opening below the seat."""
    x, y, w = back[:3]
    u, v = np.meshgrid(np.arange(-5, 6) / 10, np.arange(13, 17) / 10)
    patch = cv.remap(
        gray,
        (x + u * w).astype("f"),
        (y + v * w).astype("f"),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    ).astype("f")
    core = patch[:, 4:7].mean(1)
    return max((core - r.min(1)).mean() for r in [patch[:, :3], patch[:, -3:]]) > 12


def _family(back, size):
    x, y, w = back[:3]
    for role, layout in (
        (
            "chair",
            [
                [-0.5, 0],
                [0.5, 0],
                [0.5, 0.22],
                [0.15, 0.22],
                [0.15, 1],
                [-0.15, 1],
                [-0.15, 0.22],
                [-0.5, 0.22],
            ],
        ),
        ("chair_leg", [[-0.53, 0.18], [-0.41, 0.18], [-0.34, 1.63], [-0.42, 1.63]]),
        ("chair_leg", [[0.53, 0.18], [0.41, 0.18], [0.34, 1.63], [0.42, 1.63]]),
        ("seat", [[-0.42, 0.9], [0.42, 0.9], [0.42, 1.15], [-0.42, 1.15]]),
    ):
        yield role, ((np.array([x, y]) + w * np.array(layout)) / size).clip(0, 1)


def propose(gray):
    """Yield one separately editable family per supported chair."""
    if min(gray.shape) < 24:
        return
    raw = census(gray, ridges(gray))
    if not len(raw):
        return
    size = np.array(gray.shape[::-1])
    seen = []

    def new(item):
        x, y, w = item[:3]
        if any(np.hypot(x - h, y - k) < 0.65 * max(d, w) for h, k, d in seen):
            return False
        seen.append((x, y, w))
        return True

    for score, rows, corr in _slotted(gray, *raw):
        if min(corr) < 0.55 or score < 75 or not all(_support(gray, b) for b in rows):
            continue
        for b in rows:
            if new(b):
                yield float(score), list(_family(b, size))
    for score, rows, corr in _rolls(*raw):
        if corr < 0.38 or not plane(gray, rows):
            continue
        for x, y, w, a, *_ in rows:
            if not new((x, y, w)):
                continue
            u, v = np.array([[-0.6, 0], [0.6, 0], [0.56, 0.87], [-0.56, 0.87]]).T
            q = np.stack((x + (u - a * v) * w, y + (a * u + v) * w), axis=1)
            yield float(score), [("chair", (q / size).clip(0, 1))]
