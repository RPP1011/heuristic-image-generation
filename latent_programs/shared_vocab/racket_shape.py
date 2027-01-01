"""A strung hoop joined to a fork and projecting handle.

Work in a local ellipse coordinate frame. A field of fine periodic texture
must end at the rim. The grip must occupy a separate line beyond the hoop,
with a pair of converging supports across the intervening gap.
"""

import cv2 as cv
import numpy as np


def _ovals(energy):
    """Find elongated islands of closely spaced changes in brightness."""
    seen = set()
    field = cv.blur(energy, (5, 5))
    for threshold in (15, 28, 47, 72, 106):
        mask = cv.threshold(field, threshold, 255, cv.THRESH_BINARY)[1]
        mask = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((7, 7), "u1"))
        for c in cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv.boundingRect(c)
            if (
                min(w, h) < 17
                or max(w, h) < 24
                or max(w, h) > 0.6 * max(field.shape)
                or not 0.32 < w / h < 3
            ):
                continue
            if x == 0 or y == 0 or x + w >= field.shape[1] or y + h >= field.shape[0]:
                continue
            if not 0.28 <= cv.contourArea(c) / (w * h) <= 0.85:
                continue
            hull = cv.convexHull(c)
            if len(hull) < 6:
                continue
            (x, y), (b, a), angle = cv.fitEllipse(hull)
            if not 25 < a < max(field.shape) * 0.61 or not 0.5 < b / a < 0.88:
                continue
            key = (round(x), round(y), round(a), round(b), round(angle / 9))
            if key in seen:
                continue
            seen.add(key)
            yield x, y, a / 2, b / 2, np.deg2rad(angle - 90)


def _sample(g, z, u, v):
    x, y, a, b, t = z.astype("f").T[:, :, None]
    dx = a * np.cos(t)
    dy = a * np.sin(t)
    xx = (x + u * dx - v * b * np.sin(t)).astype("f")
    yy = (y + u * dy + v * b * np.cos(t)).astype("f")
    return cv.remap(g, xx, yy, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE).astype(
        "f"
    )


def _localized(energy, z):
    """Reject large repetitive surfaces that continue beyond the fitted rim."""
    theta = 2 * np.pi * np.arange(48) / 48
    radii = np.arange(0.2, 1.66, 0.06)
    u, v = [
        (component * radii[:, None]).ravel()
        for component in (np.cos(theta), np.sin(theta))
    ]
    q = _sample(energy, z, u, v).reshape(len(z), -1, 48)
    inside = q[:, :9].mean(1)
    outside = q[:, 18:].mean(1)
    return (np.median(inside / (outside + 5), 1) > 6.5) & (
        np.percentile(inside - outside, 25, axis=1) > 30
    )


def _periodicity(gray, z):
    """Count repetitions across the diameter, ignoring the rim itself."""
    x, y = np.mgrid[-24:24, -24:24] / 24
    values = _sample(gray, z, y.ravel(), x.ravel()).reshape(-1, 48, 48)
    window = np.clip((0.88 - np.hypot(x, y)) / 0.22, 0, 1)
    mean = (values * window).sum((1, 2), keepdims=True) / window.sum()
    spectrum = np.abs(np.fft.fftshift(np.fft.rfft2((values - mean) * window), axes=1))
    radius = np.hypot(*np.mgrid[-24:24, 0:25])
    peak = spectrum[:, (radius >= 11) & (radius < 23)].max(1)
    band = spectrum[:, (radius >= 10) & (radius < 23)].mean(1)
    coarse = spectrum[:, (radius >= 3) & (radius < 10)].mean(1)
    return peak / (band + 0.2 * coarse + 80)


def _axis(gray, z):
    """Search either end of the hoop. Projection can skew the handle axis."""
    offsets = np.arange(-0.32, 0.33, 0.08)
    angles = np.r_[offsets, offsets + np.pi]
    w = np.repeat(z, len(angles), 0)
    w[:, 4] += np.tile(angles, len(z))
    t = np.linspace(0.83, 2.3, 19)
    v = np.linspace(-0.9, 0.9, 25)
    m = _sample(gray, w, np.repeat(t, len(v)), np.tile(v, len(t))).reshape(
        len(w), len(t), len(v)
    )
    plate = m[:, 9:, 9:16]
    left = m[:, 9:, 3:8]
    right = m[:, 9:, 17:22]
    lo = left.mean(2)
    hi = right.mean(2)

    def strength(q):
        return np.clip(q / 50, 0, 1).mean(1)

    high = plate.max(2) - np.maximum(lo, hi)
    low = np.minimum(lo, hi) - plate.min(2)
    handle = np.maximum(strength(high), strength(low))
    gap = strength(abs(lo - hi))
    # Both forks follow the inward taper. Empty space separates their edges.
    k = np.rint(12 - 13 * np.linspace(0.59, 0.05, 10)).astype("i")
    rows = np.arange(10)
    first = np.stack([m[:, rows, k + j] for j in (-1, 0, 1)], 2)
    second = np.stack([m[:, rows, 24 - k + j] for j in (-1, 0, 1)], 2)
    l0 = m[:, rows, k - 3]
    r0 = m[:, rows, 24 - k + 3]
    inside = m[:, rows, 12]
    hl = first.max(2) - np.maximum(l0, inside)
    hr = second.max(2) - np.maximum(r0, inside)
    ll = np.minimum(l0, inside) - first.min(2)
    lr = np.minimum(r0, inside) - second.min(2)
    prong = strength(np.maximum(np.minimum(hl, hr), np.minimum(ll, lr)))
    bare = strength(
        np.maximum(
            np.minimum(first.max(2) - l0, second.max(2) - r0),
            np.minimum(l0 - first.min(2), r0 - second.min(2)),
        )
    )
    both = strength(np.maximum(hl, ll)) + strength(np.maximum(hr, lr))
    noise = left.std((1, 2)) + right.std((1, 2))
    score = (
        strength(np.maximum(high, low))
        + 0.5 * handle
        - 0.6 * gap
        + prong
        + 0.6 * bare
        + 0.4 * both
        - 0.0025 * noise
    )
    best = score.reshape(len(z), -1).argmax(1) + np.arange(len(z)) * len(angles)
    ok = (handle > 0.74) & (gap < 0.45) & (prong > 0.08) & (noise < 50)
    return np.where(ok[best], score[best], 0), w[best, 4]


def _parts(gray, oval, axis):
    """Use the measured ellipse and shaft direction, estimating band widths."""
    x, y, a, b, t = oval
    center = np.array([x + 0.5, y + 0.5])

    def transform(angle, u, v):
        e = np.array([np.cos(angle), np.sin(angle)])
        normal = np.array([-e[1], e[0]])
        q = center + a * np.outer(u, e) + b * np.outer(v, normal)
        return np.clip(q, 0, gray.shape[::-1])

    theta = 2 * np.pi * np.arange(12) / 12
    hoop = transform(t, np.cos(theta), np.sin(theta))
    parts = [
        ("tennis_racket", hoop),
        ("racket_strings", center + 0.90 * (hoop - center)),
    ]
    for side in (-1, 1):
        parts.append(
            (
                "racket_throat",
                transform(
                    axis,
                    [0.72, 0.8, 1.65, 1.65],
                    side * np.array([0.68, 0.49, 0.025, 0.15]),
                ),
            )
        )
    parts.append(
        (
            "racket_handle",
            transform(axis, [1.56, 2.48, 2.48, 1.56], [-0.14, -0.14, 0.14, 0.14]),
        )
    )
    return parts


def propose(gray):
    energy = cv.convertScaleAbs(cv.Laplacian(gray, cv.CV_16S))
    z = np.array(list(_ovals(energy)))
    if not len(z):
        return
    z = z[_localized(energy, z)]
    if not len(z):
        return
    periodic = _periodicity(gray, z)
    z = z[periodic > 4]
    if not len(z):
        return
    scores, axes = _axis(gray, z)
    seen = []
    for j in np.argsort(-scores):
        if not scores[j]:
            continue
        x, y, a = z[j, :3]
        end = np.array([x, y]) + 2.48 * a * np.array([np.cos(axes[j]), np.sin(axes[j])])
        if not ((end > 0) & (end < gray.shape[::-1])).all():
            continue
        if any(np.hypot(x - u, y - v) < 0.65 * max(a, r) for u, v, r in seen):
            continue
        seen.append((x, y, a))
        yield float(scores[j]), _parts(gray, z[j], axes[j])


def finer(rgb):
    """Read the high-frequency grid before the 160-pixel reduction."""
    if max(rgb.shape[:2]) < 320 or min(rgb.shape[:2]) < 0.15 * max(rgb.shape[:2]):
        return
    ratio = 320 / max(rgb.shape[:2])
    resized = cv.resize(rgb, None, fx=ratio, fy=ratio, interpolation=cv.INTER_AREA)
    gray = cv.cvtColor(resized, cv.COLOR_RGB2GRAY)
    for score, parts in propose(gray):
        yield score, [(role, q / gray.shape[::-1]) for role, q in parts]


def supplement(items, proposals):
    """Retain the first hoop when both resolutions measure the same center."""
    from .object_shapes import FORMS

    seen = [q for part, q, _ in items.rows if part.get("role") == "tennis_racket"]
    count = 0
    for score, parts in proposals:
        if len(items.rows) + len(parts) > 96:
            continue
        hoop = parts[0][1] * items.size
        if any(
            np.linalg.norm(q.mean(0) - hoop.mean(0))
            < 0.35 * max(np.ptp(q, axis=0).max(), np.ptp(hoop, axis=0).max())
            for q in seen
        ):
            continue
        root = None
        for j, (role, q) in enumerate(parts):
            index = items.add(
                role,
                FORMS[role],
                q * items.size,
                "fine-scale strung hoop with fork and handle",
                root,
                fit=round(float(score), 5),
                uncertain=True,
            )
            if j == 0:
                if index is None:
                    break
                seen.append(hoop)
                count += 1
                root = index
    return count
