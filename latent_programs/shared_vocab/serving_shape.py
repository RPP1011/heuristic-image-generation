"""Estimate oblique condiment bowls and filled bowls from unclosed boundaries.

The first pass correlates the doubled angles of image gradients with
projected circles. Local radial measurements refine the opening. Color
variation separates a textured filling from a smoother wall, without
prescribing a particular food or pigment.
"""

import cv2 as cv
import numpy as np


def kernel(k):
    y, x = np.mgrid[-5:6, -5:6]
    r = np.hypot(x, y / k)
    d = np.arctan2(y / k**2, x)
    w = np.exp(-0.5 * ((r - 4.4) * np.hypot(np.cos(d), np.sin(d) * k) / 0.55) ** 2)
    w = w / w.sum()
    return tuple(z.astype("f") for z in (np.cos(2 * d) * w, np.sin(2 * d) * w))


kernels = [(k, kernel(k)) for k in [0.38, 0.58, 0.79, 1.0]]


def candidates(gray, threshold=0.415):
    """Measure the agreement of local edge normals over scale and slope."""
    out = []
    for r in [8, 10, 12, 15, 18, 22, 27, 33, 40, 50]:
        kx = 4.4 / r
        g = cv.resize(gray, None, fx=kx, fy=kx, interpolation=cv.INTER_AREA)
        gx = cv.Sobel(g, cv.CV_32F, 1, 0, scale=0.125)
        gy = cv.Sobel(g, cv.CV_32F, 0, 1, scale=0.125)
        norm = gx * gx + gy * gy + 10.0**2
        a = (gx * gx - gy * gy) / norm
        b = 2 * gx * gy / norm
        for k, (m, n) in kernels:
            f = cv.filter2D(a, -1, m, borderType=cv.BORDER_CONSTANT) + cv.filter2D(
                b, -1, n, borderType=cv.BORDER_CONSTANT
            )
            if cv.minMaxLoc(f)[1] < threshold:
                continue
            y, x = np.where(
                (f > threshold) & (f == cv.dilate(f, np.ones((5, 5), "u1")))
            )
            for i, j in zip(y, x):
                out.append(
                    ((j + 0.5) / kx - 0.5, (i + 0.5) / kx - 0.5, r, k, 0, f[i, j])
                )
    return sorted(out, key=lambda row: -row[-1])[:45]


theta = np.arange(48, dtype="f") * np.pi / 24
cs = np.cos(theta)[None]
sn = np.sin(theta)[None]
modes = np.vstack((np.ones_like(cs), cs, sn, sn**2, cs * sn))


def sample(gray, seeds, radii):
    x, y, r, k, t = seeds[:, :5].T[:, :, None, None]
    dx = (r * radii[None, :, None]) * cs
    dy = (r * radii[None, :, None]) * sn * k + dx * t
    arr = cv.remap(
        gray,
        (x + dx).reshape(-1, 48).astype("f"),
        (y + dy).reshape(-1, 48).astype("f"),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    )
    return arr.reshape(len(seeds), -1, 48).astype("f")


def refine(gray, seeds):
    """Estimate center and axis shifts from harmonics of the measured ridge."""
    radii = np.arange(13, 48, dtype="f") / 30
    a = sample(gray, seeds, radii)
    b = a[:, 4:-4]
    l = b - a[:, :-8]
    r = b - a[:, 8:]
    response = np.minimum(l, r) + np.minimum(np.maximum(l, r), 80) * 0.32
    response = np.maximum(response, 0)
    response *= np.exp(-(((radii[4:-4, None] - 1) / 0.23) ** 2))
    arg = response.argmax(1)
    weights = np.minimum(response.max(1) / 40, 1)
    loc = radii[4:-4][arg] - 1
    u = weights[:, None, :] * modes
    m = u @ modes.T + np.eye(5)[None] * [1, 1, 1, 0.7, 1]
    v = u @ loc[:, :, None]
    d = np.linalg.solve(m, v).reshape(-1, 5).clip(-0.18, 0.18)
    dx = seeds.copy()
    dx[:, 0] += d[:, 1] * seeds[:, 2]
    dx[:, 1] += d[:, 2] * seeds[:, 2] * seeds[:, 3]
    dx[:, 2] *= 1 + d[:, 0]
    dx[:, 3] *= 1 + d[:, 3]
    dx[:, 4] += d[:, 4] * seeds[:, 3]
    return dx


def evaluate(gray, seeds):
    x = seeds[:, 0]
    radii = np.arange(3, 47, dtype="f") / 30
    v = sample(gray, seeds, radii)
    inner = v[:, 17:22].mean(1)
    outer = v[:, 32:36].mean(1)
    core = v[:, :19]
    lip = v[:, 24:31]
    peak = lip.max(1)
    lift = (peak - inner) / 45
    fall = (peak - outer) / 45
    contrast = np.minimum(lift, fall)

    def avg(z):
        return z.clip(-1, 1).mean(1)

    rising = ((lip - v[:, 20:27]) / 45).clip(-1, 1).mean(2).max(1)
    falling = ((lip - v[:, 28:35]) / 45).clip(-1, 1).mean(2).max(1)
    sharp = (
        (np.maximum(v[:, 27] - v[:, 23], v[:, 27] - v[:, 31]) / 50).clip(0, 1).mean(1)
    )
    certainty = (contrast > 0.42).reshape(len(x), 6, 8).mean(2)
    width = (lip > peak[:, None] - 18).sum(1).mean(1)
    rough = (np.abs(np.diff(core, axis=1)) / 15).clip(0, 1).mean((1, 2))
    angular = (np.abs(np.diff(core, axis=2)) / 15).clip(0, 1).mean((1, 2))
    smooth = (np.abs(np.diff(lip, axis=2)) / 15).clip(0, 1).mean(2).min(1)
    spread = (
        (np.abs(np.diff(core, axis=2)) / 15)
        .clip(0, 1)
        .mean(1)[:, :45]
        .reshape(len(x), 5, 9)
        .mean(2)
        .min(1)
    )
    return np.c_[
        seeds,
        avg(lift),
        avg(fall),
        rising,
        falling,
        sharp,
        certainty.mean(1),
        width,
        rough,
        angular,
        smooth,
        spread,
        peak.std(1),
        peak.mean(1),
        core.mean((1, 2)),
        avg(contrast[:, 2:22]),
    ]


RULE = "rim from aligned partial arcs and a distinct filling"
ROW = "paired low openings at compatible scales"


def chroma(img, anchors):
    values = np.asarray(
        [
            sample(img[:, :, i], anchors, np.arange(2, 40, dtype="f") / 30)
            for i in range(3)
        ]
    )
    col = np.ptp(values, axis=0)
    core = col[:, :19]
    ids = values.mean(0)[:, 23:29].argmax(1)
    ring = np.take_along_axis(col[:, 23:29], ids[:, None], axis=1)
    return core.mean((1, 2)), ring.mean((1, 2)), (core > 40).mean((1, 2))


def vote(gray, image, measure):
    (
        x,
        y,
        r,
        k,
        t,
        s,
        lift,
        fall,
        rising,
        falling,
        sharp,
        conf,
        width,
        rough,
        angular,
        smooth,
        spread,
        std,
        level,
        inner,
        front,
    ) = measure.T
    # An actual lip should have a ridge between the two transitions.
    base = (
        (r > 7)
        & (k > 0.30)
        & (k < 1.0)
        & (abs(t) < 0.16)
        & (lift > 0.43)
        & (rising > 0.35)
        & (sharp > 0.28)
        & (level - inner > 31)
    )
    low = (
        base
        & (k < 0.61)
        & (lift > 0.56)
        & (abs(t) < 0.1)
        & (level - inner > 60)
        & (smooth < 0.55)
        & (s > 0.46)
        & (r < 23)
        & (level > 132)
        & (std < 35)
    )
    # Compare texture in radial and angular directions, including quiet sectors.
    score = lift + sharp + rising + 0.4 * fall + 0.15 * conf - 0.006 * std
    filled = (
        base
        & (r > 14)
        & (k > 0.42)
        & (lift > 0.67)
        & (rising > 0.42)
        & (level > 94)
        & (sharp > 0.45)
        & (conf > 0.15)
        & (level - inner > 36)
        & (rough > 0.19)
        & (angular > 0.23)
        & (spread > 0.17)
        & (score > 2.35)
    )
    indices = np.flatnonzero(low | filled)
    if not len(indices):
        return
    rgb = cv.resize(image, gray.shape[::-1], interpolation=cv.INTER_AREA)
    core, ring, frac = chroma(rgb, measure[indices])
    # Large bright plates and clock faces often have a broad band. Favor
    # a narrow pale wall, or dark structured contents inside a chromatic lip.
    raised = (
        (frac > 0.68)
        & (ring < 0.70 * core)
        & (smooth[indices] < 0.50)
        & (std[indices] < 42)
        & (level[indices] > 140)
        & (width[indices] < 5)
    )
    dark = (
        (front[indices] > 0.25)
        & (core < 0.55 * ring)
        & (ring > 45)
        & (inner[indices] < 0.25 * level[indices])
        & (level[indices] > 100)
        & (std[indices] < 0.45 * level[indices])
        & (score[indices] > 2.4)
    )
    for j in indices[(raised | dark) & filled[indices]]:
        yield float(score[j]), j, RULE
    # Require independently verified rims. A qualifying pair must show
    # separate centers and nearly the same projected scale and tilt.
    group = indices[(ring < 40) & low[indices]]
    for j in group:
        for m in group:
            d = np.hypot(x[j] - x[m], y[j] - y[m]) / (r[j] + r[m])
            if (
                0.7 < d < 1.35
                and abs(x[j] - x[m]) > r[j]
                and abs(np.log(r[j] / r[m])) < 0.25
                and abs(k[j] - k[m]) < 0.16
                and abs(level[j] - level[m]) < 50
                and min(s[j], s[m]) > 0.54
                and max(falling[j], falling[m]) > 0.5
                and min(conf[j], conf[m]) > 0.2
            ):
                yield float(score[j]), j, ROW
                break


def select(gray, image, measure):
    from .dish_shape import _parts

    found = []
    seen = []
    for score, j, rule in sorted(vote(gray, image, measure), reverse=True):
        x, y, r, k, t = measure[j, :5]
        if any(np.hypot(x - u, y - v) < 0.72 * max(r, w) for u, v, w in seen):
            continue
        seen.append((x, y, r))
        width = measure[j, 12] / 30
        # The crest is inside the wall. Include half its width in the
        # inferred radius. Small low dishes expose more of the side.
        anchor = (x, y, r * (1 + width * 0.6), t, k, 0)
        body, rim, inside = _parts(gray, anchor, width * 45)
        if rule == ROW:
            q = body[1].copy()
            q[1:6, 1] += r * (1 - k) * 0.60 * np.sin(np.arange(1, 6) * np.pi / 6)
            body = ("bowl", np.clip(q, 0, gray.shape[::-1]))
        parts = [(role, q / gray.shape[::-1]) for role, q, *_ in (body, rim, inside)]
        found.append(
            (
                score,
                parts,
                rule,
                {
                    "method": "grayscale arcs and RGB material contrast",
                    "opening_ratio": round(float(k), 4),
                },
            )
        )
    return found


def detect(gray, image=None):
    if image is None or min(gray.shape) < 24:
        return []
    seeds = np.asarray(candidates(gray), dtype="f")
    if not len(seeds):
        return []
    z = refine(gray, refine(gray, seeds))
    return select(gray, image, evaluate(gray, z))
