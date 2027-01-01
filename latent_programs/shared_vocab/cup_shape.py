"""Cups with a side handle in silhouette, or an elliptical opening.

Coordinates refer to the unpadded 160-pixel grayscale image. The two views
give different evidence. An upright mug needs a bowed opening beside a
tapered body. An overhead drink needs a rim around a lighter center
or a smooth dark interior with a saucer or matching neighbor. Neither view
establishes what is in the cup.
"""

import cv2 as cv
import numpy as np

from .bowl_shape import _read


def _rings(gray, contour, plain):
    """Fit projected circles to the inside boundary of a narrow light rim."""
    (x, y), (minor, major), angle = cv.fitEllipse(contour)
    cs, sn = np.cos(np.deg2rad(angle - 90)), np.sin(np.deg2rad(angle - 90))
    radius = np.hypot(cs * major, sn * minor) / 2
    if radius < 9:
        return
    k = major * minor / (4 * radius**2)
    tilt = cs * sn * (major**2 - minor**2) / (4 * radius**2)
    if k < 0.60 or abs(tilt) > 0.22:
        return
    dx, dy = contour[:, 0, :].T
    rho = np.hypot(dx - x, (dy - y - tilt * (dx - x)) / k) / radius
    error = abs(1 - rho).mean()
    if error > 0.04:
        return

    def ellipse(theta, r):
        return (
            x + r * np.cos(theta),
            y + r * (tilt * np.cos(theta) + k * np.sin(theta)),
        )

    theta = np.arange(40) * np.pi / 20
    strip = _read(gray, *ellipse(theta, radius * np.arange(1, 49)[:, None] / 32))
    center = strip[:13].mean(0)
    trough = strip[19:32].min(0)
    rim = strip[31:39].max(0)
    exterior = strip[40:46].mean(0)
    texture = abs(np.diff(strip[:16], axis=1)).mean()
    lift = np.clip((center - trough) / 44, -1, 1).mean()
    ridge = np.clip((rim - np.maximum(exterior, trough)) / 36, -1, 1).mean()
    foam = center.mean() >= 140 and texture < 14 and lift >= 0.75 and ridge >= 0.85
    saucer = False
    if not foam:
        # A dark circle alone can easily be a lens or a wheel. Seek a
        # separate, larger saucer edge or another, similar drink nearby.
        core = strip[:24]
        if (
            k < 0.73
            or k > 1.09
            or core.mean() > 116
            or abs(np.diff(core, axis=1)).mean() > 3.5
        ):
            return
        edge = np.clip((rim - core.mean(0)) / 80, 0, 1).mean()
        if edge < 0.8:
            return
        outer = _read(gray, *ellipse(theta, radius * np.arange(38, 79)[:, None] / 32))
        contrast = np.clip((outer[4:34] - outer[10:40]) / 64, -1, 1).mean(1).max()
        saucer = lift > 0.30 and outer[:12].mean() > 175 and contrast > 0.46

    # The far side of the lip bounds the cup. Project the visible side
    # below it, with less depth when the opening is nearly circular.
    r = radius * (31 + strip[31:39].argmax(0).mean()) / 32
    body = np.column_stack(
        ellipse(np.linspace(np.pi, 3 * np.pi, 12, endpoint=False), r)
    )
    depth = 1 - min(1, k)
    # For paired dark drinks, estimate a taller cylindrical wall than
    # for a shallow cup. No direct bottom contour is available here.
    if not (foam or saucer):
        depth = np.sqrt(1 - min(1, k) ** 2)
    body[7:, 1] += depth * 2 * r
    # The whole opening was measured. Retain both boundaries so the
    # far lip survives and the middle remains a separately editable part.
    t = np.linspace(np.pi, 3 * np.pi, 12, endpoint=False)
    lip = np.column_stack(ellipse(t, r))
    opening = np.column_stack(ellipse(t, min(radius, r - 1)))
    parts = [("cup", body), ("cup_rim", lip), ("cup_opening", opening, 1)]
    if foam:
        return float((lift + ridge) / 2 - error), parts
    if saucer:
        return float((edge + contrast) / 2 - error), parts
    plain.append((x, y, r, k, float(edge - error), parts))


def _opening(gray, contour, sign, y, height, light):
    """Fit the inner wall of a possible handle. Positive x points into the mug."""
    px, py = contour[:, 0, :].T
    left = np.full(height + 1, np.inf)
    right = -left
    np.minimum.at(left, py - y, px * sign)
    np.maximum.at(right, py - y, px * sign)
    t = np.linspace(0, 1, height + 1)
    keep = (t >= 0.2) & (t <= 0.85)
    dx = t[keep] - t[keep].mean()
    a = right[keep]
    slope = a @ dx / (dx @ dx)
    if not 0.06 < slope / height < 0.5:
        return
    start = a.mean() - slope * t[keep].mean()
    wall = start + slope * t
    error = abs(right[keep] - wall[keep]).mean() / height
    width = (wall - left) / height
    if error > 0.04 or not 0.30 < width[keep].mean() < 0.86:
        return
    sample = np.interp(np.linspace(0.05, 0.95, 11), t, width)
    if sample[3:8].mean() - (sample[0] + sample[-1]) * 0.5 < 0.12:
        return

    def read(x, v):
        return _read(gray, sign * (start + x * height), y + v * height) * light

    # The band around the opening has two opposing edges. Require it
    # across many scanlines and require solid material on the other side.
    v = np.linspace(0.1, 0.9, 11)[:, None]
    pos = np.linspace(-0.67, 1.2, 42)
    x = pos + (slope / height) * v - np.interp(v, t, width)
    scan = read(x, v)
    low = scan[:, 10:18].min(1)
    inside = scan[:, 18:23].mean(1)
    back = scan[:, 3:9].mean(1)
    body = scan[:, 34:].mean(1)
    edge = np.clip((np.minimum(inside, back) - low - 7) / 38, 0, 1).mean()
    solid = np.clip((inside - body - 4) / 48, 0, 1).mean()
    if edge < 0.72 or solid < 0.82:
        return
    result = _shell(read, slope / height)
    if result is None:
        return
    support, shell = result
    score = float((edge + solid + support * 2) / 4 - error)
    # Follow the measured opening, leaving the hole unfilled. The stroke
    # width comes from the strongest return along its outside flank.
    thickness = np.clip(-2 * np.median(pos[10 + scan[:, 10:18].argmin(1)]), 0.09, 0.26)
    v = np.array([0.1, 0, 0.23, 0.58, 0.92, 1])
    arc = np.interp(v, t, left)
    arc[[0, -1]] = start + slope * v[[0, -1]]
    offsets = np.array(
        [[0, -1], [-0.6, -1], [-1, -0.25], [-1, 0.4], [-0.5, 0.95], [0, 1]]
    )
    inside = np.column_stack([(arc - start) / height, v])
    loop = np.vstack([inside, (inside + thickness * offsets)[::-1]])

    def camera(q):
        return q * (sign * height, height) + (sign * start, y)

    return score, [("cup", camera(shell)), ("cup_handle", camera(loop))]


def _shell(read, slope):
    """Confirm a straight rim and an independently tapering opposite wall."""
    x = np.linspace(0.16, 1.05, 21)
    up = np.arange(-0.74, -0.08, 0.035)[:, None]
    tilts = np.array([-0.09, 0, 0.09])
    d = up + tilts[:, None, None] * x
    m = read(x, d - 0.043) - read(x, d + 0.043)
    top = np.clip(m / 40, -0.5, 1).mean(-1)
    j, i = np.unravel_index(top.argmax(), top.shape)
    if top[j, i] < 0.75:
        return
    a = up[i, 0]
    tilt = tilts[j]
    v = np.linspace(0.03, 1.02, 21)
    dx = np.arange(1.04, 3.5, 0.04)[:, None]
    slopes = np.array([-0.4, -0.3, -0.2, -0.1, 0, 0.1])
    d = dx + slopes[:, None, None] * (v - 0.5)
    m = read(d + 0.052, v) - read(d - 0.052, v)
    end = np.clip(m / 32, -0.4, 1).mean(-1)
    j, i = np.unravel_index(end.argmax(), end.shape)
    e = dx[i, 0]
    r = slopes[j]
    if end[j, i] < 0.8 or r >= 0 or abs(slope + r) > 0.20:
        return
    xx = np.linspace(0.12, e - 0.1, 25)
    m = read(xx, a + xx * tilt - 0.045) - read(xx, a + xx * tilt + 0.045)
    peak = np.clip(m / 40, -0.5, 1).mean()
    # The lip should end at the handle-side corner. A picture frame
    # continues cleanly across the supposed top of the loop.
    outside = np.linspace(-0.7, -0.18, 10)
    continuation = read(outside, a + outside * tilt - 0.08) - read(
        outside, a + outside * tilt + 0.08
    )
    if continuation.mean() > 0.6 * m.mean():
        return
    patch = read(xx, np.linspace(0, 1, 21)[:, None])
    if peak < 0.80 or abs(patch - np.median(patch)).mean() > 17:
        return
    # The base may merge into a cast shadow. Extrapolate the walls
    # a short distance below where the handle rejoins the body.
    shell = np.array(
        [[0, a], [e - 0.5 * r, a + tilt * e], [e + r, 1.5], [slope * 1.5, 1.5]]
    )
    if shell[2, 0] - shell[3, 0] < 0.48 * e:
        return
    return (peak + end[j, i]) / 2, shell


def _candidates(gray):
    h, w = gray.shape
    plain = []
    sm = cv.GaussianBlur(gray, (3, 3), 0.66)
    for level in range(30, 235, 20):
        for c in cv.findContours(
            (sm < level).astype("u1"), cv.RETR_LIST, cv.CHAIN_APPROX_NONE
        )[0]:
            x, y, a, b = cv.boundingRect(c)
            if (
                min(x, y, w - x - a, h - y - b) < 2
                or b < 10
                or a < 9
                or len(c) > 1.74 * (a + b)
            ):
                continue
            area = cv.contourArea(c, oriented=True)
            fill = abs(area) / (a * b)
            if (
                area < 0
                and a >= 17
                and 0.55 * a <= b <= 1.15 * a
                and 0.66 < fill < 0.86
            ):
                yield _rings(gray, c, plain)
            if (
                b >= 20
                and 0.33 * b < a < 0.95 * b
                and 0.43 < fill < 0.76
                and abs(area) > 0.9 * cv.contourArea(cv.convexHull(c))
            ):
                for side in (1, -1):
                    yield _opening(gray, c, side, y, b - 1, 1 if area > 0 else -1)

    for x, y, r, k, score, parts in plain:
        if any(
            2.3 * r < np.hypot(x - a, y - b) < 8 * r
            and 0.8 * r < d < 1.25 * r
            and abs(k - ratio) < 0.13
            for a, b, d, ratio, *_ in plain
        ):
            yield score, parts


def propose(gray):
    """Yield disjoint cup hypotheses and the local part supporting each."""
    accepted = []
    for score, parts in sorted(
        filter(None, _candidates(gray)), key=lambda row: -row[0]
    ):
        center = parts[0][1].mean(0)
        if any(
            np.linalg.norm(center - c) < 0.65 * np.ptp(parts[0][1][:, 0])
            for c in accepted
        ):
            continue
        accepted.append(center)
        yield (
            score,
            [
                (role, np.clip(poly + 0.5, 0, gray.shape[::-1]), *links)
                for role, poly, *links in parts
            ],
        )
