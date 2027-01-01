"""Fit a bowl from its elliptical rim and a separate tapered base.

Works on a 160-pixel grayscale frame. Each hypothesis must explain both
arcs of a rim and the bottom outline. Colors and contents are unconstrained.

A rim is parameterized by center (u, v), horizontal radius r, slope
tilt of its diameter and height-to-width ratio k. The base depth is
measured below that center in units of r. Overhead and edge-on views
lack separate evidence for both surfaces, so this rule skips them.
"""

import cv2 as cv
import numpy as np


def _anchors(gray):
    """Find candidate rim endpoints at lateral extrema of closed contours."""
    smooth = cv.GaussianBlur(gray, (3, 3), 0.67)
    seen = []
    for level in range(25, 246, 22):
        mask = (smooth < level).astype("u1")
        for contour in cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_NONE)[0]:
            x, y, width, height = cv.boundingRect(contour)
            if (
                width < 31
                or not 0.38 * width <= height <= 1.33 * width
                or x < 1
                or x + width >= gray.shape[1]
                or len(contour) > 7 * width
                or cv.contourArea(contour) < 0.23 * width * height
            ):
                continue
            cx, cy = contour[:, 0, :].T
            left = cy[cx == x].mean()
            right = cy[cx == x + width - 1].mean()
            r = (width - 1) / 2
            u, v = x + r, (left + right) / 2
            tilt = (right - left) / (2 * r)
            if (
                abs(tilt) > 0.21
                or v - y < 0.13 * r
                or y + height - v < 0.65 * r
                or v + 0.67 * r > len(gray)
            ):
                continue
            if any(abs(u - a) + abs(v - b) + abs(r - c) < 1.8 for a, b, c in seen):
                continue
            seen.append((u, v, r))
            yield u, v, r, tilt


def _read(gray, x, y):
    """Bilinear samples on a family of contours."""
    x, y = np.broadcast_arrays(x, y)
    return (
        cv.remap(
            gray,
            x.reshape(-1, x.shape[-1]).astype("f"),
            y.reshape(-1, y.shape[-1]).astype("f"),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        .reshape(x.shape)
        .astype("f")
    )


def _rims(gray, anchors):
    """Fit both halves jointly so the stronger arc cannot dominate."""
    u, v, r, tilt = np.array(anchors).T
    # Allow some drift between the extrema and the actual rim. Keep
    # near-flat and circular alternatives in competition during fitting.
    offset, k, roll = np.meshgrid(
        np.arange(-0.16, 0.17, 0.08), np.arange(0.19, 0.86, 0.05), [-0.06, 0, 0.06]
    )
    offset, k, roll = [a.reshape(1, -1, 1) for a in (offset, k, roll)]
    theta = np.linspace(0.13, np.pi - 0.13, 21)
    U, V, R, T = [p[:, None, None] for p in (u, v, r, tilt)]
    nx, ny = np.cos(theta), np.sin(theta)
    x = U + R * nx
    y = V + R * (offset + nx * (T + roll))
    delta = np.maximum(1.0, R * 0.054)

    def arc(sign):
        center = y + R * k * ny * sign
        a, b, c, d, e = [_read(gray, x, center + delta * j) for j in (-2, -1, 0, 1, 2)]
        contrast = np.maximum.reduce([abs(c - b), abs(d - c), 0.72 * abs(b - d)])
        peak = np.maximum(abs(a - b), abs(d - e))
        local = np.clip((contrast - 3) / 13, 0, 1) * (
            0.5 + 0.5 * (contrast > 0.9 * peak)
        )
        coherence = np.maximum.reduce(
            [abs((np.sign(grad) * local).mean(2)) for grad in (d - c, c - b, d - b)]
        )
        return local.mean(2) * 0.6 + coherence * 0.4

    front, rear = arc(1), arc(-1)
    score = (front + rear) * 0.32 + np.minimum(front, rear) * 0.36
    for j, idx in enumerate(score.argmax(1)):
        yield (
            score[j, idx],
            (
                u[j],
                v[j] + r[j] * offset.ravel()[idx],
                r[j],
                tilt[j] + roll.ravel()[idx],
                k.ravel()[idx],
            ),
        )


def _base(gray, p):
    """Score both walls, lower corners and the flattened bottom separately."""
    u, v, r, tilt, k = p
    ang = np.linspace(0.18, np.pi - 0.18, 35)
    h, skew, pinch = np.meshgrid(
        np.arange(0.55, 1.46, 0.06), [-0.1, 0, 0.1], [0, 0.16, 0.3]
    )
    h, skew, pinch = [x.reshape(-1, 1) for x in (h, skew, pinch)]
    sn = np.sin(ang)
    cs = np.cos(ang)
    x = u + r * (cs * (1 - pinch * sn) + skew * sn)
    y = v + r * (h * np.minimum(1, sn * 1.075) + cs * tilt)
    wgt = max(1.1, r * 0.047)
    a, b, c, d, e = [
        _read(gray, x + cs * wgt * j, y + sn * wgt * j) for j in (-2, -0.8, 0, 0.8, 2)
    ]
    inside = b - d
    outside = np.maximum(abs(a - b), abs(d - e))
    edge = np.maximum.reduce([abs(inside), abs(c - b), abs(d - c)])
    local = (
        np.clip((edge - 5) / 19, 0, 1)
        * (0.5 + 0.5 * (edge > outside * 0.8))
        * (y < len(gray) - 1.5)
    )
    signed = local * np.sign(inside)
    segments = local.reshape(-1, 5, 7).mean(2)
    polarity = signed.reshape(-1, 5, 7).mean(2)
    fit = (
        segments.mean(1) * 0.38
        + segments.min(1) * 0.12
        + abs(polarity).mean(1) * 0.3
        + abs(signed.mean(1)) * 0.20
    )
    fit[(h[:, 0] < k + 0.24) | (v + h[:, 0] * r > len(gray) + 2)] = 0
    j = fit.argmax()
    return fit[j], np.column_stack([x[j], y[j]]), h[j, 0]


def _continuous(gray, p):
    """Reject texture that continues across the rim or varies along it."""
    u, v, r, t, k = p
    x = np.linspace(-0.95, 0.95, 39)
    z = np.sqrt(1 - x * x)
    delta = max(1, r * 0.06)

    def arc(side):
        y = v + r * (x * t + k * z * side)
        values = _read(gray, u + r * x, y + delta * np.arange(-4, 5)[:, None])
        gradient = abs(np.diff(values, axis=0))
        normal = gradient[2:6].max(0).mean()
        tangent = np.abs(np.diff(values[2:-2], axis=1)).mean()
        background = gradient[[0, 1, 6, 7]].mean()
        return normal, tangent, background

    normal, tangent, background = np.array([arc(1), arc(-1)]).T
    focus = normal / np.maximum(1, np.maximum(tangent, background))
    return (
        focus.min() > 1.15
        and focus.mean() > 2.5
        and (normal > 3 * tangent).all()
        and normal[0] > 20
    )


def _parts(gray, p, base):
    u, v, r, tilt, k = p

    def ellipse(theta):
        return np.column_stack(
            [u + r * np.cos(theta), v + r * (tilt * np.cos(theta) + k * np.sin(theta))]
        )

    def clip(q):
        return np.clip(q + 0.5, 0, gray.shape[::-1])

    shell = np.vstack(
        [ellipse(np.linspace(np.pi, 2 * np.pi, 7)), base[[6, 12, 17, 22, 28]]]
    )
    # Only the visible front lip, leaving the contents unassigned.
    front = ellipse(np.linspace(0.18, np.pi - 0.18, 6))
    offset = np.array([0, max(0.5, r * 0.03)])
    lip = np.vstack([front - offset, front[::-1] + offset])
    return [("bowl", clip(shell)), ("bowl_rim", clip(lip))]


def propose(gray):
    """Yield confident bowls with a narrow front-rim child, in input coordinates."""
    anchors = list(_anchors(gray))
    candidates = []
    for start in range(0, len(anchors), 16):
        for rim, p in _rims(gray, anchors[start : start + 16]):
            tilt, k = p[3:]
            if rim < 0.54 or abs(tilt) > 0.19 or not 0.22 <= k < 0.67:
                continue
            score, base, depth = _base(gray, p)
            total = 0.48 * rim + 0.52 * score
            # A flat plate lacks a separate wall. Tall cups have deeper bases.
            if (
                total >= 0.76
                and depth <= 1.20
                and depth - k >= 0.395
                and _continuous(gray, p)
            ):
                candidates.append((float(total), p, base))
    accepted = []
    for score, p, base in sorted(candidates, key=lambda row: -row[0]):
        if any(np.linalg.norm(np.subtract(p[:2], c)) < 0.7 * p[2] for c in accepted):
            continue
        accepted.append(p[:2])
        yield score, _parts(gray, p, base)
