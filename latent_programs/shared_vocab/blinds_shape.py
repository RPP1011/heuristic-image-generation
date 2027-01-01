"""Identify exposed horizontal slat fields from shared spacing and endpoints.

The proposed polygon is the visible band of slats. The rule can also respond
to architectural shutters or other bounded, evenly spaced louvers.
"""

import cv2 as cv
import numpy as np

from .seat_shape import read


def seeds(g):
    """Find six regularly spaced extrema in narrow vertical profiles."""
    blurred = cv.GaussianBlur(g.astype("f"), (7, 1), 1.2)
    signal = blurred - cv.GaussianBlur(blurred, (1, 9), 0, sigmaY=1.7)
    out = []
    for sign in (-1, 1):
        prof = signal * sign
        peak = (prof > 1.8) & (prof == cv.dilate(prof, np.ones((3, 1), "u1")))
        x, y = np.where(peak.T[::3])
        x *= 3
        if len(y) < 6:
            continue
        i = np.arange(len(y) - 5)[:, None] + np.arange(6)
        i = i[x[i[:, 0]] == x[i[:, -1]]]
        v = prof[y[i], x[i]]
        d = y[i].astype("f")
        # Quadratic interpolation of peak locations
        up = prof[np.maximum(0, y[i] - 1), x[i]]
        down = prof[np.minimum(len(prof) - 1, y[i] + 1), x[i]]
        d += 0.5 * (down - up) / np.maximum(0.1, 2 * v - up - down)
        pitch = ((d - d.mean(1, keepdims=True)) * (np.arange(6) - 2.5)).sum(1) / 17.5
        center = d.mean(1)
        residual = abs(
            (d - center[:, None]) / pitch[:, None] - (np.arange(6) - 2.5)
        ).max(1)
        ok = (
            (pitch > 2.5)
            & (pitch < 12)
            & (residual < 0.16)
            & (v.std(1) < 0.68 * v.mean(1))
        )
        for k in np.flatnonzero(ok):
            out.append((residual[k], x[i[k, 0]], center[k], pitch[k], sign))
    return out


def rails(g):
    row = np.array(seeds(g))
    if len(row) > 1800:
        row = row[np.linspace(0, len(row) - 1, 1800, dtype=int)]
    if len(row) < 31:
        return
    _residual, x, y, pitch, sign = row.T
    mid = np.arange(-2.5, 3)
    centers = y[:, None] + pitch[:, None] * mid
    # Check each candidate against the ends of a 15-pixel strip
    slopes = np.arange(-0.24, 0.241, 0.04)
    dx = np.array([-7, -4, 4, 7])
    sy = centers[:, None, :, None] + slopes[:, None, None] * dx
    px = x[:, None, None, None] + dx
    step = 0.5 * pitch[:, None, None, None]
    profile = cv.GaussianBlur(g.astype("f"), (3, 1), 0.65)
    v = (
        read(profile, px, sy)
        - 0.5 * (read(profile, px, sy - step) + read(profile, px, sy + step))
    ) * sign[:, None, None, None]
    fit = (v > 3).mean((2, 3))
    q = fit.max(1)
    mask = np.flatnonzero(q > 0.83)
    if not len(mask):
        return
    # For regular slats, variation along the strip is substantially less than across it.
    tilt = slopes[fit[mask].argmax(1)]
    xx = x[mask, None, None] + np.arange(-7, 8)
    yy = (
        y[mask, None, None]
        + pitch[mask, None, None] * np.arange(-2.5, 3, 0.5)[:, None]
        + tilt[:, None, None] * np.arange(-7, 8)
    )
    strip = read(profile, xx, yy)
    flat = np.mean(abs(np.diff(strip, axis=2)), axis=(1, 2))
    gap = np.mean(abs(np.diff(strip, axis=1)), axis=(1, 2))
    ratio = flat / np.maximum(gap, 1e-6)
    good = (ratio < 0.25) & (gap > 4)
    for j in np.flatnonzero(good):
        i = mask[j]
        yield x[i], y[i], pitch[i], sign[i], tilt[j], q[i], ratio[j]


def clusters(g):
    rows = list(rails(g))
    if len(rows) < 31:
        return
    x, y, p, s, t, _q, _e = np.array(rows).T
    idx = np.argsort(x)
    heads = np.arange(len(x))
    # Join adjacent seeds when their slats align and spacing agrees.
    near = np.searchsorted(x[idx], x[idx] - 8)
    counts = np.arange(len(x)) - near
    right = idx.repeat(counts)
    left = idx[
        near.repeat(counts)
        + np.arange(len(right))
        - (np.cumsum(counts) - counts).repeat(counts)
    ]
    dx = x[right] - x[left]
    dy = y[right] - y[left]
    avg = 0.5 * (p[right] + p[left])
    cycles = (dy - dx * 0.5 * (t[right] + t[left])) / avg + 0.25 * (s[left] - s[right])
    ok = (
        (abs(p[right] - p[left]) < avg * 0.14)
        & (abs(cycles - np.rint(cycles)) < 0.2)
        & (abs(dy) < avg * 4.5)
        & (abs(t[right] - t[left]) < 0.16)
    )
    if not np.any(ok):
        return
    for i, j in zip(left[ok], right[ok]):
        if heads[i] != heads[j]:
            heads[heads == heads[j]] = heads[i]
    for i in np.unique(heads):
        mask = heads == i
        if mask.sum() < 31 or np.ptp(x[mask]) < 9:
            continue
        yield np.array(rows)[mask]


def slats(g, group):
    x, y, p, s, _t, q, _e = group.T
    pitch = np.median(p)
    # Search a plane wave that best aligns the bright and dark extrema.
    center = (max(x) + min(x)) / 2
    tilt = np.linspace(-0.28, 0.28, 57)[:, None]
    scales = pitch * np.linspace(0.94, 1.06, 13)
    waves = (y[:, None, None] - (x[:, None, None] - center) * tilt) / scales
    spectrum = np.abs((np.exp(2j * np.pi * waves) * s[:, None, None]).mean(0))
    n, j = np.unravel_index(spectrum.argmax(), spectrum.shape)
    pitch = scales[j]
    tilt = tilt[n, 0]
    u = (y - (x - center) * tilt) / pitch
    signal = np.mean(np.exp(2j * np.pi * u) * s)
    align = abs(signal)
    phase = np.angle(-signal) / (2 * np.pi)
    top, bottom = np.rint([min(u) - phase - 2.5, max(u) - phase + 2.5])
    levels = (np.arange(top, bottom + 1) + phase) * pitch
    h = len(levels)
    if align < 0.8 or h < 9 or len(group) < 3.5 * h or q.mean() < 0.93:
        return None
    a = np.arange(g.shape[1])
    xx = a[None, :]
    yy = levels[:, None] + (xx - center) * tilt
    img = g.astype("f")
    peak = read(img, xx, yy)
    gap1 = read(img, xx, yy - 0.5 * pitch)
    gap2 = read(img, xx, yy + 0.5 * pitch)
    strength = peak - 0.5 * (gap1 + gap2)
    ok = (yy > 0) & (yy < len(g) - 1)
    valid = (strength > 4) & ok
    score = valid.mean(0)

    left, right = int(min(x)), int(max(x))
    while left >= 1 and score[left - 1] > 0.45:
        left -= 1
    while right < len(a) - 1 and score[right + 1] > 0.45:
        right += 1
    area = valid[:, left : right + 1]
    ratio = area.mean()

    region = strength[:, left : right + 1]
    instability = np.median(region.std(0) / np.maximum(2, region.mean(0)))
    if ratio < 0.70 or instability > 0.85 or (right - left + 1) < 4 * pitch:
        return None
    # Mortar joints repeat on alternate courses. Check for an alternating
    # column texture after removing each slat's mean and slow shading.
    for profile in [peak, gap1]:
        field = profile[:, left : right + 1]
        detail = field - cv.GaussianBlur(field, (7, 1), 1.3)
        pairs = len(detail) // 2
        diff = detail[: 2 * pairs : 2] - detail[1 : 2 * pairs : 2]
        alternation = np.mean(diff.mean(0) ** 2)
        if alternation > max(
            0.4 * np.mean(diff**2), (0.16 * np.median(abs(region))) ** 2
        ):
            return None
    # Slats must stop at a common side instead of filling the entire image.
    ends = [score[left - 3 : left] if left >= 3 else [], score[right + 1 : right + 4]]
    if not any(len(side) >= 2 and np.mean(side) < ratio - 0.30 for side in ends):
        return None
    # Trim poorly supported rows at the top and bottom of the field.
    rows = np.flatnonzero(area.mean(1) > 0.50)
    if len(rows) < 8:
        return None
    top = levels[rows[0]] - 0.5 * pitch
    bottom = levels[rows[-1]] + 0.5 * pitch
    xx = np.array([left, right + 1, right + 1, left])
    yy = np.array([top, top, bottom, bottom]) + (xx - center) * tilt
    poly = np.stack([xx, yy], 1).clip([0, 0], g.shape[::-1])
    return float((align + ratio + q.mean()) / 3), poly


def propose(gray):
    """Yield an independent polygon per visible slat field."""
    hypotheses = []
    for group in clusters(gray):
        result = slats(gray, group)
        if result:
            hypotheses.append(result)
    seen = []
    for quality, poly in sorted(hypotheses, key=lambda item: -item[0]):
        q = poly.astype("f")
        size = cv.contourArea(q)
        if any(
            cv.intersectConvexConvex(q, p)[0] > 0.5 * min(size, old) for p, old in seen
        ):
            continue
        seen.append((q, size))
        yield quality, [("horizontal_slats", poly)]
