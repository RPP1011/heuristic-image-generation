"""Search for recurring clusters of round facial marks on soft toys."""

import cv2 as cv
import numpy as np


def _marks(gray):
    """Estimate dark dot centers and radii at local scale-space maxima."""
    g = gray.astype("f")
    scales = np.array([0.55, 0.8, 1.15, 1.65, 2.35, 3.35, 4.8, 6.8, 9.75])
    levels = [cv.GaussianBlur(g, (0, 0), s) for s in scales]
    points = []
    for k in range(len(scales) - 2):
        score = levels[k + 2] - levels[k]
        peaks = (score > 13) & (score == cv.dilate(score, None))
        if k > 0:
            peaks &= score > (levels[k + 1] - levels[k - 1])
        if k < len(scales) - 3:
            peaks &= score >= (levels[k + 3] - levels[k + 1])
        y, x = np.where(peaks)
        if len(x):
            points.append(
                np.stack(
                    [x, y, np.full(len(x), 1.36 * scales[k + 1]), score[y, x]], axis=1
                )
            )
    if not points:
        return np.zeros((0, 7))
    x, y, r, s = np.vstack(points).T
    a = np.arange(16) * (2 * np.pi / 16)
    rad = r[:, None] * np.array([0.55, 1.55, 2.0])[:, None, None]

    def read(t):
        return cv.remap(
            g,
            t[0].reshape(-1, 16).astype("f"),
            t[1].reshape(-1, 16).astype("f"),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        ).reshape(3, -1, 16)

    center, outer, far = read(
        [x[:, None] + rad * np.cos(a), y[:, None] + rad * np.sin(a)]
    )
    middle = center.mean(1)
    surround = np.maximum(outer, far) - middle[:, None]
    strength = surround.mean(1)
    floor = np.sort(surround, axis=1)[:, 2]
    keep = (floor > 5) & (strength > 28) & (strength < 5 * s)
    return np.stack([x, y, r, s, middle, strength, floor], 1)[keep]


def _pairs(marks):
    """Pair compact minima with similar sizes and local contrast.

    Columns hold x, y, radius, response, center intensity, average ring
    contrast and the third-lowest of sixteen directional contrasts.
    """
    good = marks[(marks[:, 6] > 23) & (marks[:, 6] > 0.48 * marks[:, 5])]
    if len(good) < 2:
        return
    x, y, r, _, h, c, floor = good.T
    i, j = np.triu_indices(len(good), 1)
    dx = x[j] - x[i]
    dy = y[j] - y[i]
    d = np.hypot(dx, dy)
    lo = np.minimum(r[i], r[j])
    hi = np.maximum(r[i], r[j])
    keep = (
        (d > 7)
        & (d < 53)
        & (hi <= lo * 1.5)
        & (abs(h[i] - h[j]) < 0.45 * np.minimum(c[i], c[j]))
        & (np.maximum(c[i], c[j]) < 1.5 * np.minimum(c[i], c[j]))
    )
    large = (
        keep
        & (d >= 2.75 * hi)
        & (d <= 5 * lo)
        & (lo >= 2)
        & (np.minimum(floor[i], floor[j]) > 35)
    )
    small = (
        keep
        & (d >= 5.3 * hi)
        & (d <= 19 * lo)
        & (abs(dy) < 0.55 * d)
        & (np.minimum(floor[i], floor[j]) > 30)
    )
    for k in np.flatnonzero(large | small):
        p, q = good[i[k]], good[j[k]]
        if p[0] > q[0]:
            p, q = q, p
        yield small[k], p, q


def _triples(pairs, marks):
    """Look for a wider nose below small eyes, in units of eye spacing.

    For large button eyes, test both orientations and let the ears
    disambiguate. A nose is left unassigned in that case.
    """
    for small, p, q in pairs:
        v = (q - p)[:2]
        d = np.linalg.norm(v)
        if small:
            if d < 11:
                continue
            dx, dy = (marks[:, :2] - (p + q)[:2] / 2).T
            u = (dx * v[0] + dy * v[1]) / (d * d)
            w = (dy * v[0] - dx * v[1]) / (d * d)
            t = (
                (abs(u) < 0.21)
                & (w > 0.2)
                & (w < 0.72)
                & (marks[:, 2] > max(p[2], q[2]))
                & (marks[:, 2] > 0.13 * d)
                & (marks[:, 6] > 0.5 * marks[:, 5])
                & (marks[:, 2] < 0.30 * d)
                & (marks[:, 6] > 12)
            )
            for nose in marks[t]:
                yield p, q, nose
        elif (
            p[2] == q[2]
            and p[6] > 0.72 * p[5]
            and q[6] > 0.72 * q[5]
            and min(p[6], q[6]) >= 45
        ):
            for a, b in [(p, q), (q, p)]:
                yield a, b, None


def _patch(g, p, q):
    """Normalize the eye pair to (26, 32) and (38, 32)."""
    y, x = np.mgrid[-32:49, -32:33].astype("f") / 12
    center = (p + q)[:2] / 2
    a, b = (q - p)[:2]
    return cv.remap(
        g,
        (center[0] + x * a - y * b).astype("f"),
        (center[1] + x * b + y * a).astype("f"),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    )


def _ear(p):
    """Fit an exposed arc, penalizing texture inside or beyond the rim."""
    a, b, r = np.meshgrid(
        np.arange(9, 24, 2), np.arange(10, 24, 2), np.arange(5, 12, 1)
    )
    u, v, r = [q.reshape(-1, 1).astype("f") for q in (a, b, r)]
    th = np.linspace(-2.5, 0.86, 23, dtype="f")
    layers = np.array([0.35, 0.73, 1.21, 1.5], dtype="f")
    rr = r * layers[:, None, None]
    x = 32 + u + rr * np.cos(th)
    y = 32 - v + rr * np.sin(th)
    body, inside, outside, base = (
        cv.remap(
            p,
            x.reshape(-1, 23),
            y.reshape(-1, 23),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        .astype("f")
        .reshape(4, -1, 23)
    )
    edge = inside - outside
    local = np.clip(edge, -65, 65)
    purity = np.minimum(abs(inside - body), 60)
    change = local * np.clip(abs(edge) / (abs(base - outside) + purity + 1), 0, 1)
    score = abs(change.mean(1)) - 0.4 * purity.mean(1)
    score *= np.clip((u[:, 0] + v[:, 0]) / 24, 0.6, 1)
    # The arc must protrude beyond the skull. A cheek often fits the
    # inner half of a circle but lacks a supported outer half.
    coherent = np.maximum((edge > 18).mean(1), (edge < -18).mean(1))
    beyond = np.hypot(u[:, 0], v[:, 0]) - r[:, 0]
    distance = abs(inside.mean(1) - np.median(p[25:30, 22:43]))
    score -= 0.26 * distance
    score[(beyond < 9) | (coherent < 0.68)] = 0
    k = score.argmax()
    return score[k], u[k, 0], v[k, 0], r[k, 0]


def _verify(patch, p, q, nose):
    """Require contrast across the eye pair and a quiet field around the marks."""
    contrast = min(p[5], q[5])
    baseline = max(p[4], q[4])
    if nose is not None:
        dx, dy = (nose - (p + q) / 2)[:2]
        a, b = (q - p)[:2]
        u = (a * dx + b * dy) / (a * a + b * b)
        v = (a * dy - b * dx) / (a * a + b * b)
        y, x = np.mgrid[-8:9, -10:11] / 12
        keep = (((abs(x) - 0.5) ** 2 + y * y) > 0.27**2) & (
            (x - u) ** 2 + (y - v) ** 2 > 0.32**2
        )
        vals = patch[24:41, 22:43][keep]
        if (
            vals.std() > 0.31 * contrast
            or (vals < baseline + 0.35 * contrast).sum() > 10
        ):
            return False
    else:
        # Large oval eyes must be isolated and fully separated. Reject
        # uniform rows of dots and the ends of a continuous bar.
        y, x = np.mgrid[-10:11, -14:15] / 12
        vals = patch[22:43, 18:47][((abs(x) - 0.5) ** 2 + y * y) > 0.43**2]
        if vals.std() > 0.31 * contrast or patch[32, 32] < baseline + 0.48 * contrast:
            return False
        strip = patch[27:38, 5:60]
        sides = strip[:, [0, 1, 2, 3, 4, 5, -1, -2, -3, -4, -5, -6]]
        if abs(strip[:, 12:43].mean() - sides.mean()) < 0.25 * contrast:
            return False
        theta = np.linspace(0, 2 * np.pi, 20, endpoint=False)
        radius = np.array([2, 5, 6])[:, None]
        for cx in (26, 38):
            rings = cv.remap(
                patch,
                (cx + radius * np.cos(theta)).astype("f"),
                (32 + radius * np.sin(theta)).astype("f"),
                cv.INTER_LINEAR,
            )
            ring = rings[1:].mean(0) - patch[31:34, cx - 1 : cx + 2].mean()
            if ring.min() < 0.55 * ring.mean() or rings[0].std() > 0.2 * contrast:
                return False
    return vals.mean() - baseline > 0.60 * contrast


def _faces(gray, marks):
    for p, q, nose in _triples(_pairs(marks), marks):
        patch = _patch(gray, p, q)
        if not _verify(patch, p, q, nose):
            continue
        left, right = _ear(patch[:, ::-1]), _ear(patch)
        score = 0.6 * min(left[0], right[0]) + 0.2 * (left[0] + right[0])
        if score > 27 and abs(left[2] - right[2]) <= 6 and abs(left[3] - right[3]) <= 4:
            yield float(score) / 65, p, q, nose, (left, right)


def _parts(gray, p, q, nose, ears):
    """Measure head and torso outlines along rays in the eye coordinate frame."""
    mid = (p + q)[:2] / 2
    a, b = (q - p)[:2]
    basis = np.array([[a, b], [-b, a]])
    scale = np.hypot(a, b)

    def clip(points):
        return np.clip(points + 0.5, 0, gray.shape[1::-1])

    def circle(xy, r):
        theta = np.arange(8) * (np.pi / 4)
        return clip(xy + r * np.column_stack([np.cos(theta), np.sin(theta)]))

    def outline(offset, width, height, flex):
        theta = np.arange(12) * (np.pi / 6)
        rays = np.column_stack([width * np.cos(theta), height * np.sin(theta)]) @ basis
        origin = mid + offset * basis[1]
        extent = np.linspace(1 - flex, 1 + flex, 23)
        coords = origin + rays[:, None] * extent[None, :, None]
        g = cv.remap(
            gray,
            coords.astype("f"),
            None,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        ).astype("f")
        size = extent[2:-2]
        edge = np.minimum(abs(g[:, 4:] - g[:, :-4]), 80) - 80 * abs(size - 1)
        # Prefer a nearer strong boundary over crossing a second object.
        edge -= 36 * np.maximum(size - 1, 0)
        return clip(origin + rays * size[edge.argmax(1), None])

    # The torso beneath the inferred face is a pose prior refined
    # by edges. Neither a silhouette nor a stance is independently
    # verified. Overlapping toys can draw the fit into their neighbors.
    body = (
        outline(2.45, 2.15, 1.85, 0.35)
        if nose is None
        else outline(2.65, 2.4, 2.2, 0.42)
    )
    head = outline(0, 1.65, 1.35, 0.29)
    parts = [("teddy_bear", body), ("bear_head", head)]
    for sign, (_, u, v, r) in zip((-1, 1), ears):
        parts.append(
            ("ear", circle(mid + np.array([sign * u, -v]) @ basis / 12, scale * r / 12))
        )
    for eye in (p, q):
        parts.append(("eye", circle(eye[:2], eye[2])))
    if nose is not None:
        parts.append(("nose", circle(nose[:2], nose[2])))
    return [*parts[:2], *[(name, shape, 1) for name, shape in parts[2:]]]


def propose(gray):
    """Yield separate bear families with measured round ears and facial marks."""
    accepted = []
    for score, p, q, nose, ears in sorted(
        _faces(gray, _marks(gray)), key=lambda t: -t[0]
    ):
        xy = (p + q)[:2] / 2
        if any(np.linalg.norm(xy - c) < d for c, d in accepted):
            continue
        parts = _parts(gray, p, q, nose, ears)
        if any(cv.contourArea(poly.astype("f")) < 1 for _, poly, *link in parts):
            continue
        accepted.append((xy, np.linalg.norm((q - p)[:2])))
        yield score, parts
