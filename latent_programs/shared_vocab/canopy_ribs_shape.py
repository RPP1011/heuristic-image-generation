"""Find a side-on umbrella by its paired fabric panels and converging seams.

The shaft may be hidden in the crowd. Each candidate instead needs a curved
roof and a contrasting hem shared by two flanking panels. Across five cuts
through the visible dome, the seams of the central panel must converge.
"""

import cv2 as cv
import numpy as np

RULE = "two tapered seams between panels under a shared arch"
LEVELS = np.linspace(0.17, 0.85, 5)


def _pairs(rgb):
    h, w = rgb.shape[:2]
    yuv = cv.cvtColor(rgb, cv.COLOR_RGB2YCrCb)
    output = []
    for channel in [1, 2]:
        for sign in [-1, 1]:
            d = (yuv[:, :, channel].astype("i2") - 128) * sign
            if d.max() < 36:
                continue
            for threshold in (24, 36):
                _, labels, m, _ = cv.connectedComponentsWithStats(
                    (d > threshold).astype("u1")
                )
                x, y, b, l, a = m[1:].T
                ok = (
                    (x >= 1)
                    & (x + b < w)
                    & (y > 1)
                    & (y < 0.73 * h)
                    & (b >= 7)
                    & (b <= w * 0.53)
                    & (l >= 5)
                    & (l <= 1.25 * b)
                    & (a > 0.27 * b * l)
                    & (a < 0.84 * b * l)
                )
                idx = np.flatnonzero(ok)
                if len(idx) < 2:
                    continue
                for i in idx:
                    span = x[idx] + b[idx] - x[i]
                    gap = x[idx] - x[i] - b[i]
                    valid = (
                        (span >= 29)
                        & (span <= 146)
                        & (gap > 0.15 * span)
                        & (gap < 0.45 * span)
                        & (b[i] > 0.17 * span)
                        & (b[idx] > 0.17 * span)
                        & (np.abs(y[idx] - y[i]) < 0.2 * span)
                        & (l[idx] > 0.105 * span)
                        & (l[i] > 0.105 * span)
                        & (l[i] < 0.40 * span)
                        & (l[idx] < 0.40 * span)
                    )
                    for j in idx[valid]:
                        # The lowest few pixels at each outer tip determine
                        # the baseline independently of the material between.
                        left, right = x[i], x[j] + b[j] - 1
                        width = right - left + 1
                        tip = max(2, int(width * 0.06))
                        local = labels[:, left : right + 1]
                        p, q = local == i + 1, local == j + 1
                        yl = np.where(p[:, :tip])[0].max()
                        yr = np.where(q[:, -tip:])[0].max()
                        dy = (yr - yl) / (right - left)
                        if abs(dy) > 0.36:
                            continue
                        iy, ix = np.where(p | q)
                        height = np.percentile(yl + ix * dy - iy, 98) + 1
                        if height < 0.12 * width or height > 0.36 * width:
                            continue
                        output.append(
                            [left, right, yl, yr, height, channel, sign, b[i], b[j]]
                        )
    return yuv, np.array(output)


def _arch(d):
    return np.maximum(0, 1 - (d * 2 - 1) ** 2) ** 0.72


def _points(q, d, level):
    x, z, yl, yr, h = q[:5]
    xx = x + (z - x) * d
    yy = yl + (yr - yl) * d - h * level
    return np.stack(np.broadcast_arrays(xx, yy), axis=-1)


def _fabric(rgb, q):
    x, z, _, _, _, u, s, w1, w2 = q
    d = np.linspace(0.1, 0.9, 33)
    cap = _arch(d)
    c = np.stack(
        [
            cap + 0.16,
            cap - 0.12,
            0.75 * cap,
            0.52 * cap,
            0.30 * cap,
            np.full_like(cap, 0.12),
            np.full_like(cap, -0.16),
        ]
    )
    v = cv.remap(
        rgb,
        _points(q, d, c).astype("f"),
        None,
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    ).astype("f")
    top = np.linalg.norm(v[0] - v[1], axis=-1)
    low = np.linalg.norm(v[5] - v[6], axis=-1)
    inner = (
        np.linalg.norm(v[2] - v[3], axis=-1) + np.linalg.norm(v[3] - v[4], axis=-1)
    ) * 0.5
    diff = np.clip((np.minimum(top, low) - inner) / 48, 0, 1).mean()
    if (
        (top > 25).mean() <= 0.6
        or (low > 25).mean() <= 0.65
        or diff <= 0.36
        or inner.mean() >= 42
    ):
        return
    # Both side patches must clear the intervening strip along the
    # same chromatic axis. They may have different lighting.
    patch = np.expand_dims(v[2:5].mean(0).astype("u1"), 0)
    level = (
        cv.cvtColor(patch, cv.COLOR_RGB2YCrCb)[0, :, int(u)].astype(float) - 128
    ) * s
    width = z + 1 - x
    left = w1 / width
    right = 1 - w2 / width
    axis = (left + right) * 0.5

    def wing(p):
        j = round((p - 0.1) * 40) + np.arange(-2, 3)
        return level[j.clip(0, 32)].mean()

    wings = min(wing(left * 0.55), wing(right * 0.55 + 0.45))
    if wings < 20 or wings - wing(axis) < 16:
        return
    return float(diff)


def _seams(yuv, q):
    x, z, _, _, _, u, s, w1, w2 = q
    d = np.linspace(0.06, 0.94, 45)
    strip = cv.remap(
        yuv[:, :, int(u)],
        _points(q, d, LEVELS[:, None] * _arch(d)).astype("f"),
        None,
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    ).astype("f")
    profile = (strip - 128) * s
    center = round((0.5 * (w1 + z - x + 1 - w2) / (z - x + 1) - 0.06) * 50)
    border = profile[:, 2:] - profile[:, :-2]
    left = np.argmin(border[:, :center], axis=1) + 1
    right = np.argmax(border[:, center:], axis=1) + 1 + center
    i = np.arange(len(profile))
    power = np.minimum(-border[i, left - 1], border[i, right - 1])
    if power.min() < 10:
        return
    # Least squares slope of each seam against height. All fields are
    # expressed as fractions of the full horizontal canopy width.
    t = (LEVELS - LEVELS.mean())[:, None]
    edges = 0.06 + 0.02 * np.column_stack([left, right])
    slope = (edges * t).sum(0) / (t * t).sum()
    center = edges.mean(0)
    residual = abs(center + t * slope - edges).mean()
    taper = (slope[0] - slope[1]) * np.ptp(LEVELS)
    if residual > 0.012 or not 0.045 < taper < 0.32:
        return
    ends = center + (np.array([[0], [1]]) - LEVELS.mean()) * slope
    if ends.min() < 0.025 or ends.max() > 0.975 or ends[1, 1] - ends[1, 0] < 0.06:
        return
    return ends, float(taper), float(residual)


def detect(gray, image=None):
    """Return the canopy and its measured center panel in thumbnail coordinates."""
    if image is None or min(gray.shape) < 24:
        return []
    size = gray.shape[::-1]
    rgb = (
        image
        if image.shape[:2] == gray.shape
        else cv.resize(image, size, interpolation=cv.INTER_AREA)
    )
    yuv, pairs = _pairs(rgb)
    candidates = []
    for q in pairs:
        fabric = _fabric(rgb, q)
        if fabric is None:
            continue
        measured = _seams(yuv, q)
        if measured is None:
            continue
        ends, taper, error = measured
        u = np.linspace(0, 1, 11)
        crest = _points(q, u, _arch(u))
        a, b = np.linspace(*ends[1], 5), ends[0, ::-1]
        # Keep the child on the same polygonal roof as the parent.
        panel = np.vstack([_points(q, a, np.interp(a, u, _arch(u))), _points(q, b, 0)])
        parts = [
            ("umbrella", np.clip((crest + 0.5) / size, 0, 1)),
            ("umbrella_panel", np.clip((panel + 0.5) / size, 0, 1)),
        ]
        candidates.append(
            (
                fabric - 5 * error,
                parts,
                RULE,
                {
                    "seam_taper": round(taper, 3),
                    "seam_error": round(error, 4),
                    "method": "tilted hem and panel convergence",
                },
            )
        )
    found = []
    for candidate in sorted(candidates, key=lambda z: -z[0]):
        q = candidate[1][0][1]
        if not any(
            np.linalg.norm(q.mean(0) - other[1][0][1].mean(0)) < 0.35 * np.ptp(q[:, 0])
            for other in found
        ):
            found.append(candidate)
    return found
