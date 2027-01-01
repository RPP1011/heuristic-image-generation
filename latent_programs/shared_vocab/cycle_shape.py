"""Side-view bicycles with open wheels, fork, stays and inner frame."""

from itertools import combinations

import cv2 as cv
import numpy as np


def _templates():
    """Dark tire band between a lighter interior and the background."""
    for radius in range(9, 17):
        d = radius + 4
        ys, xs = np.mgrid[-d : d + 1, -d : d + 1]
        dist = np.hypot(xs, ys) - radius
        width = 0.55 + 0.035 * radius
        kernel = np.zeros_like(dist)
        for offset, weight in [(0, -1), (-1, 0.5), (1, 0.5)]:
            band = np.exp(-0.5 * ((dist / width - 2.8 * offset) ** 2))
            kernel += weight * band / band.sum()
        yield radius, kernel.astype("f")


_TEMPLATES = list(_templates())
_WINDOW = np.ones((7, 7), "u1")


def _pairs(gray):
    """Keep similarly sized wheels at a plausible wheelbase and height."""
    h, w = gray.shape
    if h < 25 or w < 35:
        return []
    results = []
    for frame in (gray, cv.resize(gray, (w // 2, h // 2), interpolation=cv.INTER_AREA)):
        height, width = frame.shape
        sx, sy = w / width, h / height
        padded = cv.copyMakeBorder(frame.astype("f"), 6, 6, 6, 6, cv.BORDER_REPLICATE)
        for radius, template in _TEMPLATES:
            if width < 3.7 * radius or height < 2.65 * radius:
                break
            z = cv.matchTemplate(padded, template, cv.TM_CCORR)
            if z.max() < 12:
                continue
            peak = cv.dilate(z, _WINDOW)
            ys, xs = np.where((z == peak) & (z >= 12))
            for x, y, contrast in zip(xs.tolist(), ys.tolist(), z[ys, xs].tolist()):
                u = (x + radius - 1.5) * sx - 0.5
                v = (y + radius - 1.5) * sy - 0.5
                r = radius * (sx + sy) * 0.5
                if 1.6 * r < v < h - 0.88 * r:
                    results.append((contrast, u, v, r))
    discs = []
    for _, x, y, r in sorted(results, reverse=True):
        if any((a - x) ** 2 + (b - y) ** 2 < (0.8 * r) ** 2 for a, b, _ in discs):
            continue
        discs.append((x, y, r))
        if len(discs) >= 24:
            break
    out = []
    for a, b in combinations(sorted(discs), 2):
        x, y, r = a
        xx, yy, R = b
        mean = (r + R) * 0.5
        if abs(r - R) > 0.26 * mean or abs(y - yy) > 0.4 * mean + 1:
            continue
        if 2.4 * mean < xx - x < 3.7 * mean:
            out.append((a, b))
    return out


_ANGLES = np.arange(48, dtype="f") * np.pi / 24
_RAYS = np.array([0, 0.10, 0.45, 0.64, 0.75, 0.96, 1, 1.04, 1.2, 1.3], dtype="f")[
    :, None, None, None
]


def _rims(gray, pairs):
    """Test each tire on both sides of the axle and check for a dark hub."""
    x, y, r = np.asarray(pairs, dtype="f").T[..., None]
    d = _RAYS * r
    rays = (
        cv.remap(
            gray,
            (x + d * np.cos(_ANGLES)).reshape(-1, 48),
            (y + d * np.sin(_ANGLES)).reshape(-1, 48),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        .astype("f")
        .reshape(-1, 2, len(pairs), 48)
    )
    rim = rays[5:8].min(0)
    inside = rays[2:5].mean(0)
    outside = rays[8:].mean(0)
    hub = np.clip((inside.mean(-1) - rays[:2].min((0, 3))) / 50, -0.5, 1)
    contrast = np.clip((np.minimum(inside, outside) - rim) / 35, -0.5, 1)
    lower = contrast[:, :, :24].mean(2)
    upper = contrast[:, :, 24:].mean(2)
    support = np.clip(((inside + outside) * 0.5 - rim) / 40, -0.5, 1).mean(2)
    # The two lower arcs should be clear. Allow some obstruction above.
    # Require a dark patch at one hub, even when the other is occluded.
    center = inside.mean(-1) - rays[:2].mean((0, 3))
    valid = (lower > 0.34) & (upper > 0.28) & (support > 0.58) & (hub > 0.38)
    score = 0.4 * lower.mean(0) + 0.25 * upper.mean(0) + 0.35 * support.mean(0)
    return np.where(valid.all(0) & (center.max(0) > 40), score, 0)


def _frame(gray, pair):
    """Look for two inward supports rising from the hubs, and a tube between them."""
    (x, y, r), (X, Y, R) = pair
    gray = gray.astype("f")
    wheelbase = 3.13

    def sample(a, b):
        return cv.remap(
            gray,
            (x + a * (X - x) / wheelbase).astype("f"),
            (y + a * (Y - y) / wheelbase - b * (r + R) / 2).astype("f"),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )

    u = np.linspace(0.1, 0.9, 18)

    def rod(x, y, X, Y):
        # Contrast of a slender line against its parallel flanks.
        x, y, X, Y = [a.reshape(-1, 1) for a in np.broadcast_arrays(x, y, X, Y)]
        theta = np.arctan2(Y - y, X - x)
        cx, cy = x + (X - x) * u, y + (Y - y) * u
        width = 0.14 + 1.0 / (r + R)
        low, high = [
            sample(cx - q * np.sin(theta), cy + q * np.cos(theta))
            for q in [-width, width]
        ]
        center = sample(cx, cy)
        return np.clip(((low + high) * 0.5 - center) / 40, -0.5, 1).mean(1)

    shift, offset = np.meshgrid(
        np.linspace(0.15, 0.75, 13), np.linspace(-0.10, 0.10, 5)
    )

    def support(hub, sign):
        a = hub + offset
        b = a + sign * shift
        v = rod(a, 0, b, 1.48)
        best = v.argmax()
        return v[best], b.ravel()[best]

    left, lt = support(0, 1)
    right, rt = support(wheelbase, -1)
    if min(left, right) < 0.21 or max(left, right) < 0.38:
        return

    # Require another line through the open gap between wheels. A search
    # next to a wheel can mistake a tangent along the tire for a seat tube.
    heights, slopes = np.meshgrid(
        np.linspace(0.05, 1.48, 24), np.linspace(-0.65, 0.65, 21)
    )
    inner = rod(
        wheelbase * 0.4, heights - slopes, wheelbase * 0.6, heights + slopes
    ).max()
    if inner < 0.48:
        return
    score = (left + right + inner) / 3
    top = np.array(
        [
            [x + t * (X - x) / wheelbase, y + t * (Y - y) / wheelbase - 0.91 * (r + R)]
            for t in (lt, rt)
        ]
    )
    return score, top


def _parts(gray, pair, top):
    """The measured wheel contours and upper ends define the parent extent."""
    unit = np.column_stack([np.cos(_ANGLES[::4]), np.sin(_ANGLES[::4])])
    wheels = [np.array([x, y]) + unit * (r + 0.8) for x, y, r in pair]
    a, b = wheels
    outline = np.vstack([a[[6, 7, 8]], top, b[[10, 11, 0, 2, 3]], a[[3, 4]]])
    return [
        (role, np.clip(q + 0.5, 0, gray.shape[::-1]))
        for role, q in zip(("bicycle", "wheel", "wheel"), (outline, *wheels))
    ]


def _choose(gray, pairs):
    if not pairs:
        return
    best = 0
    for score, pair in zip(_rims(gray, pairs), pairs):
        if score < 0.61:
            continue
        frame = _frame(gray, pair)
        if frame is None:
            continue
        strength, top = frame
        fit = float(0.7 * score + 0.3 * strength)
        if fit > best:
            best = fit
            parts = _parts(gray, pair, top)
    if best:
        yield best, parts


def propose(gray):
    """Yield the strongest supported bicycle in unpadded camera coordinates."""
    yield from _choose(gray, _pairs(gray))
