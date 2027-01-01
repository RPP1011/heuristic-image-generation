"""Recover a receding aperture row and independently check its supporting airframe."""

import cv2 as cv
import numpy as np


def _openings(gray):
    # A horizontal closing estimates the unbroken surface through a small hole.
    relief = cv.morphologyEx(gray, cv.MORPH_BLACKHAT, np.ones((1, 23), "u1"))
    _, _, stats, centers = cv.connectedComponentsWithStats((relief > 22).astype("u1"))
    _x, _y, w, h, area = stats.T
    indices = np.flatnonzero(
        (area >= 5)
        & (w >= 1)
        & (w <= 20)
        & (h >= 3)
        & (h <= 0.5 * len(gray))
        & (w <= 1.15 * h)
        & (h <= 5 * w)
        & (area > 0.35 * w * h)
    )
    return np.column_stack([centers[indices] + 0.5, stats[indices]])


def _rows(a):
    if len(a) < 4:
        return
    x, y, _, __, w, h, _area = a.T
    dx = x[None, :] - x[:, None]
    dy = y[None, :] - y[:, None]
    step = dx / ((w[:, None] + w[None, :]) / 2)
    relative = h[:, None] / h[None, :]
    valid = (
        (step > 0.72)
        & (step < 4.8)
        & (np.abs(dy) < 0.9 * dx)
        & (relative > 0.49)
        & (relative < 2)
        & (dx < 3 * np.minimum(h[:, None], h[None, :]))
    )
    left, right = np.where(valid)
    following = {}
    for i, j in zip(left, right):
        following.setdefault(i, []).append(j)
    if len(following) < 3:
        return
    chains = []
    for start in sorted(following, key=lambda i: x[i]):
        for nxt in following[start]:
            line = [start, nxt]
            while line[-1] in following:
                i, j = line[-2:]
                prev = dx[i, j]
                slope = (y[j] - y[start]) / (x[j] - x[start])
                options = []
                for k in following[j]:
                    scale = dx[j, k] / prev
                    if not 0.5 < scale < 2.0:
                        continue
                    deviation = abs(dy[j, k] - slope * dx[j, k])
                    if deviation > max(0.9, 0.14 * h[k]):
                        continue
                    if abs(2 * h[j] - h[i] - h[k]) > 0.5 * h[j] + 1:
                        continue
                    options.append((deviation + 2 * abs(1 - scale * h[i] / h[k]), k))
                if not options:
                    break
                line.append(min(options)[1])
            if len(line) >= 4:
                chains.append(line)
    taken = set()
    for line in sorted(chains, key=len, reverse=True):
        if len(taken.intersection(line)) >= len(line) * 0.65:
            continue
        taken.update(line)
        yield a[line]


def _cabin(row, gray=None):
    # Use a convex outline when resolved. One-pixel apertures only give bounds.
    if gray is not None:
        relief = cv.morphologyEx(gray, cv.MORPH_BLACKHAT, np.ones((1, 23), "u1"))
    for _, __, x, y, w, h, _area in row.astype(int):
        q = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
        if gray is not None and w > 2:
            mask = (relief[y : y + h, x : x + w] > 22).astype("u1")
            pieces, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
            if pieces:
                hull = cv.convexHull(max(pieces, key=cv.contourArea))
                arc = cv.arcLength(hull, True)
                contour = cv.approxPolyDP(hull, 0.012 * arc, True).reshape(-1, 2)
                if 4 <= len(contour) <= 12:
                    q = contour + [x + 0.5, y + 0.5]
        yield "cabin_window", q


def _intake(gray, u, v, scale):
    for level in (45, 65, 85):
        contours, _ = cv.findContours(
            (gray < level).astype("u1"), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
        )
        for q in contours:
            x, y, w, h = cv.boundingRect(q)
            if (
                x < u
                or y < v
                or not 0.5 * scale < w < 2 * scale
                or not 0.68 < w / h < 1.45
            ):
                continue
            if cv.contourArea(q) < 0.59 * w * h:
                continue
            perimeter = cv.convexHull(q)
            edge = (
                cv.approxPolyDP(
                    perimeter, 0.022 * cv.arcLength(perimeter, True), True
                ).reshape(-1, 2)
                + 0.5
            )
            if 6 <= len(edge) <= 12:
                return edge


def _wing(g, u, v, scale, intake):
    # Search for a long ridge running over the intake from the vanishing region.
    _cx, cy = intake.mean(axis=0)
    X = np.arange(int(u), g.shape[1])
    if len(X) < scale * 1.5:
        return
    slopes, offsets = np.meshgrid(
        np.arange(-0.45, 0.16, 0.025), np.arange(int(v), int(cy - 0.55 * scale))
    )
    if not slopes.size:
        return
    Y = offsets.reshape(-1, 1) + (X - u) * slopes.reshape(-1, 1)
    j = np.int32(np.rint(Y))
    d = max(2, round(0.24 * scale))
    A, B, C = [g[np.clip(j + t, 0, len(g) - 1), X].astype(float) for t in [-d, 0, d]]
    quality = np.minimum(B - A, B - C).mean(axis=1)
    k = np.argmax(quality)
    if quality[k] < 10:
        return
    a, b = Y[k, [0, -1]]
    return np.array(
        [
            [u, a - 0.65 * d],
            [g.shape[1], b - 0.4 * d],
            [g.shape[1], b + 0.4 * d],
            [u, a + 0.65 * d],
        ]
    )


def _receding(g, row):
    H, W = g.shape
    x, y, _, __, w, h, _ = row.T
    scale = np.median(h)
    if scale < 7 or np.median(h / w) < 1.4 or max(h) < 1.55 * min(h):
        return
    pitch = np.diff(x) / (h[1:] * h[:-1])
    if pitch.std() > 0.32 * pitch.mean():
        return
    mirror = h[0] < h[-1]
    if mirror:
        g = np.ascontiguousarray(g[:, ::-1])
        x = W - x
    m, b = np.polyfit(x, h, 1)
    slope, base = np.polyfit(x, y, 1)
    if m > -0.1 or np.max(abs(h - m * x - b)) > 0.22 * scale:
        return
    u = -b / m
    v = slope * u + base
    if not max(x) < u < W - scale or not 0 < v < H - scale:
        return
    intake = _intake(g, u, v, scale)
    if intake is None:
        return
    wing = _wing(g, u, v, scale, intake)
    if wing is None:
        return
    lines = cv.createLineSegmentDetector(cv.LSD_REFINE_STD, 1).detect(g)[0]
    if lines is None:
        return
    top = []
    bottom = []
    for x0, y0, x1, y1 in lines.reshape(-1, 4):
        if abs(x0 - x1) < 0.37 * scale or max(x0, x1) > u:
            continue
        s = (y0 - y1) / (x0 - x1)
        c = y0 - s * x0
        if abs(s * u + c - v) > 0.67 * scale:
            continue
        if 0 < c < base - b and s > 0:
            top.append((abs(x0 - x1), c))
        if c > base + b and s < min(0, slope):
            bottom.append((c, s))
    if not top or not bottom:
        return
    c, s = max(bottom)
    fuselage = np.array(
        [[0, max(top)[1]], [u, v], [max(0, (H - c) / s), min(H, c)], [0, min(H, c)]]
    )
    if mirror:
        for q in (fuselage, wing, intake):
            q[:, 0] = W - q[:, 0]
    center = intake.mean(axis=0)
    return [
        ("airplane", fuselage),
        ("aircraft_wing", wing),
        ("jet_engine", center + 1.18 * (intake - center)),
        ("engine_intake", intake, 2),
        *_cabin(row, g[:, ::-1] if mirror else g),
    ]


def _tiny(g):
    relief = cv.morphologyEx(g, cv.MORPH_BLACKHAT, np.ones((1, 7), "u1"))
    _, _, stats, centers = cv.connectedComponentsWithStats((relief > 23).astype("u1"))
    _x, _y, w, h, area = stats.T
    indices = np.flatnonzero(
        (area >= 1)
        & (w <= 5)
        & (h >= 2)
        & (h <= 9)
        & (w <= 1.25 * h)
        & (h <= 4 * w)
        & (area > 0.55 * w * h)
    )
    return np.column_stack([centers[indices] + 0.5, stats[indices]])


def _clean(g, v):
    x, y, _, __, _w, h, _a = v.T
    step = np.diff(x)
    if min(step) < 1.5 or np.std(step) > 0.24 * np.mean(step):
        return False
    if np.std(h) > 0.28 * np.mean(h) or max(h) > 6:
        return False
    if abs(y[0] - y[-1]) > 0.35 * (x[-1] - x[0]):
        return False
    if np.min(y) < np.mean(h) * 1.2:
        return False
    z = np.polyval(np.polyfit(x, y, 1), x)
    if np.max(abs(z - y)) > 0.9:
        return False
    roof = g[(y - h * 0.9).astype(int), x.astype(int)]
    return np.mean(roof) > 120 and np.std(roof) < 30


def _lateral(g, row):
    x, y = row[:, :2].T
    m, z = np.polyfit(x, y, 1)
    u = np.arange(g.shape[1])
    # A pale, elongated body interrupted by dark apertures and a raised fin.
    centers = z + m * u
    cut = g[
        np.clip(
            np.round(centers + np.arange(-12, 13)[:, None]).astype(int), 0, len(g) - 1
        ),
        u,
    ].astype(float)
    relief = np.maximum(cut[8:11].max(0), cut[13:16].max(0))
    good = (
        (relief > cut[:5].min(0) + 20)
        & (relief > cut[-5:].min(0) + 28)
        & (relief > 175)
    )
    spans = np.flatnonzero(
        np.diff(
            np.r_[
                0,
                cv.morphologyEx(
                    good[None, :].astype("u1"), cv.MORPH_CLOSE, np.ones((1, 5), "u1")
                )[0],
                0,
            ]
        )
    ).reshape(-1, 2)
    for l, r in spans:
        if not l <= min(x) < max(x) <= r or r - l < 72 or good[l:r].mean() < 0.77:
            continue
        lines = cv.createLineSegmentDetector(cv.LSD_REFINE_STD, 1).detect(g)[0]
        if lines is None:
            return
        for a, b, c, d in lines.reshape(-1, 4):
            if b > d:
                a, b, c, d = c, d, a, b
            scale = r - l
            if (
                not 0.115 * scale < d - b < 0.44 * scale
                or not 0.28 < abs(c - a) / (d - b) < 1.15
            ):
                continue
            if (
                not 0.18 * scale < z + m * a - b < 0.43 * scale
                or abs(z + m * c - d) > scale * 0.18
            ):
                continue
            sign = 1 if a < c else -1
            tail, nose = (l, r) if sign > 0 else (r, l)
            if abs(a - tail) > 0.14 * scale or abs(c - tail) > 0.3 * scale:
                continue
            roof = 12 - np.argmax(np.diff(cut[1:10, l:r].mean(1))) - 2
            belly = np.argmin(np.diff(cut[15:24, l:r].mean(1))) + 4

            def h(t):
                return z + m * t

            q = np.array(
                [
                    [tail, h(tail)],
                    [a - 4 * sign, b],
                    [a, b],
                    [c, h(c) - roof],
                    [nose - sign * 9, h(nose) - roof],
                    [nose, h(nose) + 2],
                    [nose - sign * 6, h(nose) + belly],
                    [tail + sign * 18, h(tail) + belly],
                ]
            )
            return [("airplane", q), *_cabin(row)]


def detect(gray, image=None):
    """Measure a converging or side-on window row with independent structural support."""
    for name, points, check in [
        ("receding cabin, converging edges, intake and wing", _openings, _receding),
        ("parallel cabin, long body and swept fin", _tiny, _lateral),
    ]:
        a = points(gray)
        if len(a) > 180:
            continue
        for row in _rows(a):
            if check is _lateral and (len(row) < 5 or not _clean(gray, row)):
                continue
            family = check(gray, row)
            if family:
                return [
                    (
                        0.79,
                        [
                            (role, np.clip(q / gray.shape[::-1], 0, 1), *owner)
                            for role, q, *owner in family
                        ],
                        name,
                        {"openings": len(row)},
                    )
                ]
    return []
