"""Find closed, front-facing ranges with dark glazing and a lighter base.

Fit the glazing first. Look *outside* it for a control or cooktop band and
a drawer ending at a distinct shadow. Neither a dark screen nor an isolated
row of controls is sufficient. Coordinates refer to the unpadded gray image
at a longest side of 160 pixels.
"""

import cv2 as cv
import numpy as np


def _fronts(gray):
    """Order near-rectangular threshold contours from top left, clockwise."""
    smooth = cv.GaussianBlur(gray, (3, 3), 0.5)
    seen = []
    for level in (32, 48, 64, 80, 100, 120, 140, 160):
        mask = cv.compare(smooth, level, cv.CMP_LT)
        for contour in cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv.boundingRect(contour)
            if (
                w < 18
                or not 0.38 * w <= h <= 1.05 * w
                or x < 1
                or x + w >= gray.shape[1]
                or y < 0.4 * w
                or y + h >= gray.shape[0] - 1
                or cv.contourArea(contour) < 0.57 * (w - 1) * (h - 1)
            ):
                continue
            if any(
                abs(xx - x) + abs(yy - y) + abs(ww - w) + abs(hh - h) < 3
                for xx, yy, ww, hh in seen
            ):
                continue
            q = cv.approxPolyDP(contour, 0.10 * h, True).reshape(-1, 2)
            if len(q) != 4:
                q = cv.approxPolyDP(contour, 0.18 * h, True).reshape(-1, 2)
            if len(q) != 4:
                continue
            q = np.roll(q, -np.argmin(q.sum(axis=1)), 0)
            if q[1, 1] > q[3, 1]:
                q = q[[0, 3, 2, 1]]
            sides = q[[1, 2, 2, 3]] - q[[0, 3, 1, 0]]
            if (
                np.min(sides[:2, 0]) < 0.74 * (w - 1)
                or np.max(abs(sides[:2, 1])) > 0.27 * w
                or np.min(sides[2:, 1]) < 0.55 * (h - 1)
                or np.max(abs(sides[2:, 0])) > 0.21 * h
            ):
                continue
            seen.append((x, y, w, h))
            yield q


def _sample(gray, q, n):
    """Rectify the front to width 40, extending its grid on all sides."""
    x, y = np.meshgrid(np.arange(-20, 61) / 40, np.arange(-30, n + 31) / n)
    tl, tr, br, bl = q
    points = (
        tl
        + (tr - tl) * x[..., None]
        + (bl - tl) * y[..., None]
        + (br + tl - tr - bl) * (x * y)[..., None]
    )
    return cv.remap(
        gray, points.astype("f"), None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
    ).astype("f")


def _contrast(rows):
    """Evidence for a light-to-dark step along a strip, in grayscale units."""
    return np.clip(rows[:-4] - rows[4:], -60, 60).mean(1)


def _support(p, n):
    """Check all four sides, then the two additional bands outside them."""
    core = p[32 : 29 + n, 23:58]
    if core.mean() > 130 or core.std() > 48:
        return
    top = _contrast(p[:, 23:58])
    side = _contrast(p[32 : 29 + n].T)
    edges = [
        top[26:31].max(),
        -top[n + 26 : n + 31].min(),
        side[16:21].max(),
        -side[56:61].min(),
    ]
    if min(edges) < 27:
        return
    # Search outward from both borders for the shadow beyond a light band.
    up = _contrast(p[30::-1, 23:58])[6:21]
    down = _contrast(p[30 + n :, 23:58])[6:21]
    if up.max() < 30 or down.max() < 20:
        return
    u = up.argmax() + 8
    v = down.argmax() + 8
    base = n + 30 + v
    drawer = p[n + 33 : base - 2, 24:57]
    controls = p[32 - u : 28, 24:57]
    # A train or window grid often has a stripe that continues on both
    # sides, or two equally featureless bands.
    continuation = _contrast(p[base - 4 : base + 5, 1:14])
    opposite = _contrast(p[base - 4 : base + 5, 67:80])
    if (
        drawer.mean() - core.mean() < 32
        or abs(np.diff(drawer, axis=1)).mean() > 2
        or abs(np.diff(controls, axis=1)).mean() < 1.2
        or np.minimum(continuation, opposite).max() > 0.5 * down.max()
    ):
        return
    score = (sum(edges) + 2 * (up.max() + down.max())) / (8 * 60)
    return float(score), u, v


def _extension(gray, q, width):
    """Look past a narrow occluder for glass between the same two ledges."""
    top, bottom = (round(y) for y in q[:, 1].reshape(2, 2).mean(1))
    pad = max(2, round(width * 0.10))
    if top < pad or bottom + pad >= len(gray):
        return q
    middle = gray[top + pad : bottom - pad].astype("f")
    value = middle[:, q[:, 0].min() + pad : q[:, 0].max() - pad].mean()
    dark = middle.mean(0)
    above = gray[top - pad : top].mean(0)
    below = gray[bottom + 1 : bottom + pad + 1].mean(0)
    match = (abs(dark - value) < 25) & (np.minimum(above, below) - dark > 30)
    edges = np.flatnonzero(np.diff(np.r_[False, match, False])).reshape(-1, 2)
    for left, right in edges:
        if not 0.35 * width <= right - left <= width:
            continue
        extended = q.copy()
        if 0 < left - q[:, 0].max() < 0.5 * width:
            extended[[1, 2], 0] = right - 1
        elif 0 < q[:, 0].min() - (right - 1) < 0.5 * width:
            extended[[0, 3], 0] = left
        else:
            continue
        return extended
    return q


def _opening(gray, q, n):
    """Find a lighter central aperture inside a full-width dark door."""
    panel = _sample(gray, q, n)[30 : 30 + n, 20:61]
    for level in range(40, 141, 10):
        mask = (panel > level).astype("u1")
        for cnt in cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv.boundingRect(cnt)
            if (
                18 <= w <= 30
                and 0.22 * n <= h <= 0.55 * n
                and abs(x + w / 2 - 20) <= 3
                and abs(y + h / 2 - n / 2) <= 0.12 * n
                and cv.contourArea(cnt) >= 0.40 * w * h
            ):
                a = np.array([x, x + w, x + w, x])[:, None] / 40
                b = np.array([y, y, y + h, y + h])[:, None] / n
                tl, tr, br, bl = q
                return 0.5 + (tl + a * (tr - tl)) * (1 - b) + (bl + a * (br - bl)) * b


def _parts(gray, q, width, n, u, v):
    """Estimate casing depth and margins from the measured band separation."""
    if n >= 25:
        q = _extension(gray, q, width)
        new_width = np.ptp(q[:, 0])
        if new_width > width * 1.35:
            n = round(n * width / new_width)
            width = new_width
    tl, tr, br, bl = q.astype(float) + 0.5

    # The top and bottom of the casing run parallel to the measured edges.
    # Extend vertically to avoid exaggerating convergence far from the glass.
    def outline(margin, above, below):
        dx = margin * width
        return np.clip(
            [
                tl + [-dx, -above],
                tr + [dx, -above],
                br + [dx, below],
                bl + [-dx, below],
            ],
            0,
            gray.shape[::-1],
        )

    scale = width / 40
    if n >= 25:
        # Full-width dark door. The upper seam is below the control panel.
        shell = outline(0.10, scale * (u + 8), scale * v)
        parts = [("oven", shell), ("oven_door", q + 0.5)]
        opening = _opening(gray, q, n)
        if opening is not None:
            parts.append(("oven_window", opening))
        return parts
    # Flatter dark aperture with an opaque rim around it. The lower seam
    # can mark the top of the drawer.
    shell = outline(0.24, scale * (u + 9), scale * (v + 9))
    door = outline(0.20, scale * 5, scale * 6)
    return [("oven", shell), ("oven_door", door), ("oven_window", q + 0.5)]


def propose(gray):
    """Yield scored estimates of the range with its door and optional glazing."""
    candidates = []
    for q in _fronts(gray):
        tl, tr, br, bl = q
        width = (tr[0] + br[0] - tl[0] - bl[0]) / 2
        height = (br[1] + bl[1] - tl[1] - tr[1]) / 2
        n = round(40 * height / width)
        if width < 17 or not 17 <= n <= 34 or q[:, 1].mean() < 0.85 * width:
            continue
        support = _support(_sample(gray, q, n), n)
        if support:
            score, u, v = support
            candidates.append(
                (score, q.mean(0), width, _parts(gray, q, width, n, u, v))
            )
    seen = []
    for score, center, width, parts in sorted(candidates, key=lambda row: -row[0]):
        if any(np.linalg.norm(center - p) < 0.6 * width for p in seen):
            continue
        seen.append(center)
        yield score, parts
