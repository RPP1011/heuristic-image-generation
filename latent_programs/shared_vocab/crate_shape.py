"""Individually editable citrus in dense, perspective-varying displays.

Local spacing supplies a scale for each peak independently. A group needs
successive neighbors at compatible scales and valleys between their lobes.
"""

import cv2 as cv
import numpy as np

from .herd2_shape import rectangularity

theta = np.arange(24) * np.pi / 12
unit = np.c_[np.cos(theta), np.sin(theta)]


def scan(rgb):
    """Locate compact luminance peaks with broad warm-color support."""
    c = cv.cvtColor(rgb, cv.COLOR_RGB2HSV)
    h, s, v = cv.split(c)
    warm = ((h >= 3) & (h <= 32) & (v > 70) & (s > 92)).astype("f")
    if warm.sum() < 1600 or cv.blur(warm, (19, 19)).max() < 0.73:
        return
    raw = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    g = cv.GaussianBlur(raw.astype("f"), (7, 7), 1.1)
    broad = cv.GaussianBlur(g, (0, 0), 3.1)
    detector = g - 0.50 * broad
    y, x = np.where(
        (detector == cv.dilate(detector, np.ones((7, 7), "u1")))
        & (g - broad > 4)
        & (cv.blur(warm, (7, 7)) > 0.72)
    )
    if len(y) < 7:
        return
    if len(y) > 400:
        js = np.argsort(-(g[y, x] - broad[y, x]))[:400]
        x = x[js]
        y = y[js]
    dists = np.hypot(x - x[:, None], y - y[:, None])
    # Center distance to two closest distinct highlights estimates diameter.
    ds = np.partition(dists, 2, axis=1)[:, 1:3].mean(1)
    k = (ds > 6) & (ds < 52)
    if k.sum() < 7:
        return
    centers = np.c_[x, y][k].astype("f")
    ds = ds[k]
    radii = np.arange(1, 17) * 0.05
    xy = (
        centers[:, None, None]
        + unit * ds[:, None, None, None] * radii[None, :, None, None]
    ).astype("f")

    def sample(img):
        q = cv.remap(
            img,
            xy.reshape(-1, 24, 2),
            None,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        return q.reshape(len(xy), 16, 24, -1)

    a = sample(g)[:, :, :, 0]
    rim = a[:, 5:14].argmin(1)
    trough = a[:, 5:14].min(1)
    delta = a[:, :2].mean(1) - trough
    fall = (delta > 10).mean(1)
    rise = (a[:, -3:].max(1) - trough > 5).mean(1)
    width = (rim + 6) * 0.05
    radius = np.median(width, axis=1) * ds
    c = sample(rgb)[:, :5].mean((1, 2))
    r, g, b = c.T
    color = (g - b) / np.maximum(r - b, 5)
    sat = r - b
    cov = sample(warm)[:, :7].mean((1, 2, 3))
    return np.c_[
        centers,
        ds,
        radius,
        fall,
        rise,
        delta.mean(1),
        color,
        sat,
        cov,
        width.std(1),
        c.mean(1),
    ]


def groups(z):
    """Form connected sets across changes in apparent diameter."""
    fall, rise, drop, hue, sat, cov = z.T[[4, 5, 6, 7, 8, 9]]
    valid = (
        (fall > 0.84)
        & (drop > 14)
        & (hue > 0.18)
        & (hue < 0.83)
        & (cov > 0.88)
        & (sat > 110)
        & (rise > 0.15)
    )
    if valid.sum() < 7:
        return
    z = z[valid]
    x, y, d, hue, sat, avg = z.T[[0, 1, 2, 7, 8, 11]]

    def delta(v):
        return abs(v[:, None] - v)

    dist = 2 * np.hypot(delta(x), delta(y)) / (d[:, None] + d)
    close = (
        (dist > 0.75)
        & (dist < 1.37)
        & (delta(np.log(d)) < 0.34)
        & (delta(hue) < 0.10)
        & (delta(avg) < 32)
        & (delta(sat) < 42)
    )
    visited = set()
    for j in range(len(z)):
        if j in visited:
            continue
        chain = {j}
        pending = [j]
        while pending:
            others = set(np.flatnonzero(close[pending.pop()])) - chain
            pending.extend(others)
            chain.update(others)
        visited |= chain
        idx = sorted(chain)
        if len(idx) >= 7:
            yield np.c_[z[idx], close.sum(1)[idx]]


RULE = "dense citrus packing with local scale and repeated troughs"


def supported(rows):
    # High radial contrast and recovery in several directions reject
    # textured swaths (e.g. toppings) which lack intervening troughs.
    return (
        len(rows) >= 10
        and rows[:, 12].mean() > 2.30
        and rows[:, 4].mean() > 0.95
        and rows[:, 5].mean() > 0.48
        and rows[:, 6].mean() > 40
    )


def edge_coherence(rgb, rows):
    """Compare unoriented flank directions per peak before averaging over the group.

    Parallel ridges have one dominant axis even when alternating light and dark.
    Circular flanks spread the gradient energy over both axes.
    """
    g = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY).astype("f")
    t = cv.GaussianBlur(g, (5, 5), 0.89)
    dx = cv.Sobel(t, cv.CV_32F, 1, 0)
    dy = cv.Sobel(t, cv.CV_32F, 0, 1)
    ratios = []
    for x, y, d in rows[:, :3]:
        radius = d * 0.5
        r = int(radius)
        yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
        dist = np.hypot(xx, yy)
        mask = (dist <= radius) & (dist > 0.22 * radius)
        a = np.clip(int(y) + yy[mask], 0, len(g) - 1)
        b = np.clip(int(x) + xx[mask], 0, g.shape[1] - 1)
        # Doubling the angle makes opposite gradients vote for the same axis.
        grad = dx[a, b] + 1j * dy[a, b]
        mag = abs(grad)
        unit_grad = grad / (mag + 1e-4)
        ratios.append(abs((mag * unit_grad**2).sum()) / (mag.sum() + 1e-3))
    return float(np.mean(ratios))


def detect(gray, image=None):
    """Infer individual centers. The ordinary scene budget limits insertion."""
    if image is None or min(gray.shape) < 20:
        return []
    small = cv.resize(image, gray.shape[::-1], interpolation=cv.INTER_AREA)
    h, s, v = cv.split(cv.cvtColor(small, cv.COLOR_RGB2HSV))
    if np.count_nonzero((h >= 3) & (h <= 32) & (v > 70) & (s > 92)) < 360:
        return []
    scale = 320 / max(image.shape[:2])
    if min(image.shape[:2]) * scale < 2:
        return []
    rgb = cv.resize(image, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    z = scan(rgb)
    if z is None:
        return []
    size = np.array(rgb.shape[1::-1])
    result = []
    for rows in groups(z):
        if not supported(rows):
            continue
        anchors = rows[:, :3].copy()
        anchors[:, 2] *= 0.45
        if rectangularity(rgb, anchors) > 0.28:
            continue
        coherence = edge_coherence(rgb, rows)
        if coherence > 0.5:
            continue
        for row in rows:
            x, y, d, r, fall, rise = row[:6]
            radius = np.clip(r, 0.44 * d, 0.52 * d)
            outline = np.clip(([x + 0.5, y + 0.5] + radius * unit[::2]) / size, 0, 1)
            score = fall + rise * 0.3 + row[12] * 0.09 - 0.5 * row[10]
            result.append(
                (
                    float(score),
                    [("orange", outline)],
                    RULE,
                    {
                        "method": "RGB spacing and repeated curved flanks",
                        "contacts": int(row[12]),
                        "edge_coherence": round(coherence, 5),
                    },
                )
            )
    return sorted(result, key=lambda z: -z[0])
