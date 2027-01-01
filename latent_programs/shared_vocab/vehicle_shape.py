"""Recognise buses in oblique views with both end and side visible.

A long grounded base and two meeting roof lines give a coarse 3-D box.
Fit the three supporting uprights, rectify both faces and look for aligned
window bands with sustained divisions. A band denotes the glazing across
one face of one deck, not a claim about individual pane boundaries.
Side-on, tightly cropped and partly hidden vehicles are often missed.
"""

import cv2 as cv
import numpy as np

# Both rectified faces share this vertical coordinate. Row 4 is near the
# roof, row 67 near the ground. Keep a small margin beyond each edge.
_HEIGHTS = np.linspace(-0.07, 1.20, 80)


def _bases(g):
    """Seek a long lower envelope of connected tyre and undercarriage shadows."""

    h, w = g.shape
    seen = []
    for threshold in [16, 28, 42, 62, 88, 112]:
        mask = cv.morphologyEx(
            (g < threshold).astype("u1"), cv.MORPH_CLOSE, np.ones((1, 5), "u1")
        )
        for contour in cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0]:
            _, y, dx, dy = cv.boundingRect(contour)
            if dx < 42 or y + dy < 0.46 * h or y + dy > h - 4:
                continue
            xx, yy = contour.reshape(-1, 2).T
            above = yy > y + dy - 0.18 * dx
            xx = xx[above]
            yy = yy[above]
            left, right = xx.min(), xx.max()
            width = right - left
            if width < 42 or left < 1 or right > w - 2:
                continue
            bottom = np.zeros(width + 1)
            np.maximum.at(bottom, xx - left, yy)
            if np.count_nonzero(bottom) < 0.91 * width:
                continue
            first, last = (
                np.percentile(bottom[: width // 3], 80),
                np.percentile(bottom[-width // 3 :], 80),
            )
            if not first or not last:
                continue
            trend = np.linspace(first, last, width + 1)
            if np.percentile(np.abs(bottom - trend), 75) > 0.053 * width:
                continue
            if any(
                abs(a - left) + abs(b - right) + abs(c - first) + abs(d - last) < 6
                for a, b, c, d in seen
            ):
                continue
            seen.append((left, right, first, last))
            yield tuple(float(v) for v in (left, right, first, last))


def _lines(g):
    """Long, potentially receding edges. Work at native resolution."""
    lines = cv.createLineSegmentDetector(0, 1).detect(g)[0]
    if lines is None:
        return np.empty((0, 4))
    lines = lines.reshape(-1, 4)
    lines = np.where(
        (lines[:, 2] > lines[:, 0])[:, None], lines, lines[:, [2, 3, 0, 1]]
    )
    return lines[
        (lines[:, 2] - lines[:, 0] >= 13)
        & (np.abs(lines[:, 3] - lines[:, 1]) <= 0.65 * (lines[:, 2] - lines[:, 0]))
    ]


def _roofs(bases, lines):
    """The two visible roof edges must meet above the projected support."""

    for left, right, base_left, base_right in bases:
        w = right - left
        subset = lines[
            (lines[:, 0] >= left - 0.19 * w)
            & (lines[:, 2] <= right + 0.19 * w)
            & (lines[:, 2] - lines[:, 0] >= w * 0.18)
            & (lines[:, 1] + lines[:, 3] < base_left + base_right - 0.56 * w)
        ]
        subset = subset.tolist()
        for x1, y1, x2, y2 in subset:
            if x1 - left > 0.22 * w:
                continue
            for x3, y3, x4, y4 in subset:
                if (
                    abs(x3 - x2) > 0.35 * w
                    or abs(y3 - y2) > 0.29 * w
                    or right - x4 > 0.22 * w
                    or (x2 - x1) + (x4 - x3) < 0.58 * w
                ):
                    continue
                t1 = (y2 - y1) / (x2 - x1)
                t2 = (y4 - y3) / (x4 - x3)
                if t2 - t1 < 0.09 or min(abs(t1), abs(t2)) > 0.23:
                    continue
                if (base_left + base_right) / 2 - min(y2, y3) > 1.21 * w:
                    continue
                if abs((x4 - x1) - w) > 0.32 * w:
                    continue
                if abs(x3 - x2) > 0.16 * w or abs(y3 - y2) > 0.125 * w:
                    # Bridge a missing corner only if the lines meet within the gap.
                    xc = (y2 - y3 + t2 * x3 - t1 * x2) / (t2 - t1)
                    if not x2 - 2 < xc < x3 + 2:
                        continue
                    yc = y2 + t1 * (xc - x2)
                    yield (
                        (left, right, base_left, base_right),
                        (x1, y1, xc, yc, xc, yc, x4, y4),
                    )
                    continue
                yield (
                    (left, right, base_left, base_right),
                    (x1, y1, x2, y2, x3, y3, x4, y4),
                )


def _refine(g, base, roof):
    """Fit three uprights and measure each projected face independently."""

    left, right, base_left, base_right = base
    x1, y1, x2, y2, x3, y3, x4, y4 = roof
    w = right - left
    corner_x = (x2 + x3) / 2
    corner_y = (y2 + y3) / 2
    center = (base_left + base_right) / 2
    h = center - corner_y
    if (
        not 0.38 * w < h < 1.26 * w
        or max(abs(left - x1), abs(right - x4)) > 0.38 * h + 2
    ):
        return
    if abs((x4 - x1) - w) > 0.29 * h + 3:
        return
    if abs((y1 - y4) - (base_left - base_right)) > 0.44 * h:
        return
    gx = np.abs(cv.Sobel(g, cv.CV_32F, 1, 0, ksize=3) / 4)
    gy = np.abs(cv.Sobel(g, cv.CV_32F, 0, 1, ksize=3) / 4)
    uv = np.arange(0.06, 0.96, 0.03)

    def read(data, x, y):
        x, y = np.broadcast_arrays(x, y)
        return cv.remap(
            data,
            x.astype("f"),
            y.astype("f"),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )

    def upright(x, y, u, z):
        # Search slope and lateral offset. Penalise crossing horizontal edges.
        t, o = np.meshgrid(
            np.linspace(-0.2, 0.2, 11), np.arange(-0.11 * h - 1, 0.11 * h + 2)
        )
        t, o = t.reshape(-1, 1), o.reshape(-1, 1)
        X = x + o + t * uv * (z - y)
        Y = y + uv * (z - y)
        dx = read(gx, X, Y)
        strength = (
            np.clip(dx / 28, 0, 1) - 0.3 * np.clip(read(gy, X, Y) / 28, 0, 1)
        ).mean(1)
        best = np.argmax(
            strength
            - 0.1 * abs(t.ravel())
            - 0.16 * abs(o.ravel()) / (0.11 * h + 1)
            - 0.25 * abs((x + o + t * (z - y)).ravel() - u) / (0.2 * h + 2)
        )
        return (
            float(strength[best]),
            float(x + o[best, 0]),
            float(x + o[best, 0] + t[best, 0] * (z - y)),
        )

    left_edge, x1, x_left = upright(x1, y1, left, base_left)
    right_edge, x4, x_right = upright(x4, y4, right, base_right)
    corner, corner_x, x_corner = upright(
        corner_x, corner_y, corner_x + (x_left - x1 + x_right - x4) * 0.5, center
    )
    if (
        min(x_corner - x_left, x_right - x_corner) < 0.15 * w
        or min(corner_x - x1, x4 - corner_x) < 0.15 * w
    ):
        return
    X = np.array([[x1, corner_x, x4], [x_left, x_corner, x_right]])
    Y = np.array(
        [
            [y1, corner_y, y4],
            [base_left, center + abs(base_left - base_right) * 0.5, base_right],
        ]
    )

    # Include overhang above the roof and road beneath the contact line.
    def panel(i):
        u = np.linspace(0.04, 0.96, 45)
        v = _HEIGHTS[:, None]

        def warp(q):
            p = q[:, i, None] * (1 - u) + q[:, i + 1, None] * u
            return p[0] * (1 - v) + p[1] * v

        return read(g.astype("f"), warp(X), warp(Y))

    P, Q = panel(0), panel(1)
    # Check that the ground continues beyond the contact edge.
    ground = np.hstack([P, Q])
    if ground[-4:].mean() + 12 < ground[69:73].mean():
        return

    def support(P):
        # Bottom is near row 67. The road below should be relatively smooth.
        shadow = P[58:67].min(0)
        below = P[69:].mean(0)
        contrast = np.clip((below - shadow) / 38, 0, 1).mean()
        darkness = np.clip((P[8:45].mean(0) - shadow) / 45, 0, 1).mean()
        road = abs(np.diff(P[69:], axis=1)).mean()
        return contrast, darkness, road

    def bars(P):
        grad = P[2:] - P[:-2]
        quality = np.maximum(
            abs(np.clip(grad / 34, -1, 1).mean(1)),
            np.clip(abs(grad) / 46, 0, 1).mean(1) * 0.6,
        )
        roof = quality[1:12].max()
        belt = quality[25:46].max()
        lower = quality[37:56].max()
        seam = quality[8:26].max()
        # Require the same orientation across several rows to score a divider.
        dx = P[:, 2:] - P[:, :-2]
        length = 9
        v = np.clip(dx / 26, -1, 1)
        cs = np.cumsum(v, axis=0)
        peak = abs(cs[length:] - cs[:-length]) / length
        div = peak[11:31].mean(1).max()
        return [roof, belt, lower, seam, div]

    feats = [
        left_edge,
        right_edge,
        corner,
        *support(P),
        *support(Q),
        *bars(P),
        *bars(Q),
    ]
    return np.array(feats), X, Y, P, Q


def _assess(features, X, Y):
    """Require two substantial, differently oriented faces sharing a post."""
    (
        left,
        right,
        corner,
        road_left,
        shadow_left,
        texture_left,
        road_right,
        shadow_right,
        texture_right,
        *bands,
    ) = features
    roof, belt, lower, seam, div = np.reshape(bands, (2, -1)).mean(0)
    support = min(road_left, road_right) * 0.65 + min(shadow_left, shadow_right) * 0.35
    total = (
        min(left, right) * 0.8
        + (left + right + corner) * 0.4
        + support * 1.3
        + roof * 0.8
        + belt * 0.8
        + lower * 0.45
        + seam * 0.5
        + div * 1.4
        - (texture_left + texture_right) * 0.013
    )
    if (
        min(left, right) < 0.34
        or corner < 0.5
        or max(texture_left, texture_right) > 6
        or np.ptp(X[0]) < 0.9 * np.ptp(Y)
        or np.min(np.diff(X[0])) < 0.18 * np.ptp(X[0])
        or np.diff(np.diff(Y[0]) / np.diff(X[0]))[0] < 0.105
    ):
        return 0
    if total >= 4.45:
        return min(1.0, float(total) / 6.5)
    return 0


def _windows(X, Y, P, Q):
    """Fit one or two rows of windows from shared horizontal edge peaks."""

    def energy(P):
        gradient = np.clip((P[2:] - P[:-2]) / 35, -1, 1)
        return np.pad(0.6 * abs(gradient.mean(1)) + 0.4 * abs(gradient).mean(1), 1)

    A, B = energy(P), energy(Q)
    v = _HEIGHTS

    def edge(a, b, c):
        i = np.arange(a, b)
        return i[(A[i] + B[i] - 0.045 * abs(c - i)).argmax()]

    # A second deck requires both a tall body and a supported central belt.
    double = np.ptp(X[0]) / np.ptp(Y) < 1.40 and max((A + B)[24:35]) > 1.1
    intervals = (
        [(edge(7, 13, 9), edge(16, 24, 19)), (edge(26, 36, 30), edge(40, 51, 45))]
        if double
        else [(edge(7, 20, 14), edge(31, 50, 41))]
    )
    for start, end in intervals:
        for i, F in enumerate((A, B)):
            a, b = [v[idx - 2 + F[idx - 2 : idx + 3].argmax()] for idx in (start, end)]
            if b - a < 0.08:
                continue

            def xy(u, v, i=i):
                def sample(q):
                    p = q[:, i] * (1 - u) + q[:, i + 1] * u
                    return p[0] * (1 - v) + p[1] * v

                return sample(X), sample(Y)

            yield np.array([xy(0.055, a), xy(0.945, a), xy(0.945, b), xy(0.055, b)])


def _parts(X, Y, P, Q):
    def perimeter(q):
        return np.r_[q[0], q[1, ::-1]]

    return [("bus", np.column_stack([perimeter(X), perimeter(Y)]))] + [
        ("bus_window", poly) for poly in _windows(X, Y, P, Q)
    ]


def propose(gray):
    """Yield the strongest bus and its window bands in unpadded frame coordinates."""
    bases = list(_bases(gray))
    if not bases:
        return
    best = 0
    parts = []
    for base, roof in _roofs(bases, _lines(gray)):
        fit = _refine(gray, base, roof)
        if fit is None:
            continue
        features, x, y, p, q = fit
        score = _assess(features, x, y)
        if score > best:
            best = score
            parts = _parts(x, y, p, q)
    if parts:
        yield (
            best,
            [(name, np.clip(poly + 0.5, 0, gray.shape[::-1])) for name, poly in parts],
        )
