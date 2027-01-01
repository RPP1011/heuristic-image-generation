"""Find upright, dark bottles with exposed shoulders and a lighter label.

The detector receives only the unpadded grayscale frame. The cap and neck
propose a location. Fit both flanks, then look for three transverse edges
at the start and end of a contrasting band and at the foot. Clear bottles,
hidden labels and cropped necks are outside this narrow search.
"""

import cv2 as cv
import numpy as np


def _shoulder_template(size, ratio):
    """Neck width is the unit of length until both body edges are found."""
    u = round(1.65 * size)
    v = round(0.5 * size)
    y, x = np.mgrid[-v:round((ratio + 1.25) * size) + 1, -u:u + 1]
    radius = size * (0.5 + 0.69 * np.clip(y / size - ratio, 0, 1))
    mask = (np.minimum(y + 0.5, radius - abs(x)) + 0.5).clip(0, 1)
    return cv.GaussianBlur(mask.astype("f"), (3, 3), 0.6), u, v


_TEMPLATES = [
    (size, ratio, *_shoulder_template(size, ratio))
    for size in (4, 5, 6, 8, 11, 15)
    for ratio in (1.65, 2.6)
]


def _sample(gray, x, y):
    x, y = np.broadcast_arrays(x, y)
    return cv.remap(
        gray, x.astype("f"), y.astype("f"), cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    ).astype("f")


def _tops(gray):
    """A dark neck needs a horizontal top and two outward shoulder edges."""
    h, w = gray.shape
    peaks = []
    for size, ratio, kernel, dx, dy in _TEMPLATES:
        if kernel.shape[0] >= h or kernel.shape[1] >= w:
            continue
        scores = -cv.matchTemplate(gray, kernel, cv.TM_CCOEFF_NORMED)
        local = cv.dilate(scores, np.ones((5, 5), "u1"))
        ys, xs = np.where((scores > 0.69) & (local == scores))
        for y, x in zip(ys, xs):
            if y + dy + (ratio + 3) * size <= h:
                peaks.append((x + dx, y + dy, size, ratio, scores[y, x]))
    if not peaks:
        return
    x, y, scale, ratio, _score = np.asarray(peaks).T[:, :, None]

    def read(u, v):
        return _sample(gray, x + scale * u, y + scale * v)

    across = np.linspace(-0.40, 0.40, 7)
    cap = read(across, -0.33) - read(across, 0.25)
    height = ratio * np.linspace(0.21, 0.93, 11)
    d = np.linspace(0.15, 0.84, 9)
    radius = 0.5 + 0.69 * d
    good = np.clip(cap / 20, 0, 1).mean(1) > 0.75
    for sign in (-1, 1):
        neck = read(sign * 0.80, height) - read(sign * 0.24, height)
        outer = read(sign * (radius + 0.34), ratio + d)
        inner = read(sign * (radius - 0.34), ratio + d)
        step = read(sign * 0.82, ratio - 0.15) - read(sign * 0.82, ratio + 1.15)
        good &= (
            ((neck > 9).mean(1) > 0.72)
            & ((outer - inner > 9).mean(1) > 0.72)
            & (step[:, 0] > 6)
        )
    for index in np.flatnonzero(good):
        yield peaks[index]


def _flanks(gray, top):
    """Joint fit of width and lean. Neither flank can carry the other."""
    x, y, size, ratio, _ = top
    height = np.linspace(ratio + 1.13, ratio + 3.30, 12)
    slopes = np.arange(-0.12, 0.121, 0.06)
    radii = np.arange(0.82, 1.60, 0.085)
    side = np.array([-1.0, 1.0])[:, None, None]
    u = (
        slopes[:, None, None, None, None] * height
        + radii[:, None, None, None] * side
        + np.array([-0.45, -0.15, 0.15, 0.45])[:, None]
    )
    values = _sample(
        gray, x + size * u.reshape(-1, len(height)), y + size * height
    ).reshape(u.shape)
    a, b, c, d = np.moveaxis(values, 3, 0)
    change = (c - b) * side[:, 0]
    nearby = np.maximum(abs(a - b), abs(c - d))
    edge = np.clip((change - 4) / 20, 0, 1) * (0.4 + 0.6 * (change > 0.85 * nearby))
    support = edge.mean(-1)
    fit = 0.5 * (support.mean(-1) + support.min(-1))
    i, j = np.unravel_index(fit.argmax(), fit.shape)
    return float(fit[i, j]), slopes[i], radii[j] * 2 * size


def _band(gray, top, slope, width):
    """Measure label boundaries and the foot at sixteenths of body width."""
    x, y, size, ratio, _ = top
    start = y + (ratio + 1) * size
    ys = np.arange(-4, 56)[:, None] * width / 16 + start
    xs = x + (ys - y) * slope + np.arange(-12, 13) * width / 16
    strip = _sample(gray, xs, ys)
    core = strip[4:, 7:18]
    dy = np.clip(strip[6:, 7:18] - strip[2:-4, 7:18], -95, 95)
    step = dy.mean(1)
    quality = abs(step) * np.maximum(0, 1 - dy.std(1) / 110)
    rises = np.flatnonzero((step > 16) & (quality > 14))
    falls = np.flatnonzero((step < -16) & (quality > 14))
    if not len(rises) or not len(falls):
        return
    a, b, c = np.meshgrid(rises[rises <= 20], falls, rises)
    # Leave room for dark glass above and below the label.
    valid = (
        (a >= 3) & (a <= 16)
        & (b - a >= 7) & (b - a <= 23)
        & (c - b >= 5) & (c - b <= 16)
        & (c >= 24) & (c < 50) & (c * width / 16 + start < len(gray))
    )
    if not valid.any():
        return
    a, b, c = a[valid], b[valid], c[valid]
    best = np.argmax(quality[a] + quality[b] + quality[c])
    a, b, c = a[best], b[best], c[best]
    if np.clip(np.stack([dy[a], -dy[b], dy[c]]) / 35, 0, 1).mean(1).min() < 0.70:
        return

    # The panel must stand out across the body, not merely at its center.
    upper, panel, lower = core[:a - 1], core[a + 1:b - 1], core[b + 1:c - 1]
    glass = np.vstack([upper, lower]).mean(0)
    change = panel.mean(0) - glass
    if (
        change.mean() < 32
        or change.min() < 0.43 * change.mean()
        or panel.mean(1).std() > 0.25 * change.mean()
        or abs(upper.mean() - lower.mean()) > 45
        or core[c + 2:c + 5].mean() - lower.mean() < 20
    ):
        return
    # The side boundaries must persist down to the foot. A label may
    # temporarily reverse their contrast.
    sides = strip[4:4 + c]
    edges = sides[:, [2, -3]] - sides[:, [6, -7]]
    support = (abs(edges) > 15).mean(0)
    exposed = np.vstack([edges[:a], edges[b:]])
    if support.min() < 0.50 or (exposed > 15).mean() < 0.60:
        return
    if core[:c, 2:-2].std(1).mean() > 19:
        return
    return start + width * np.array([a, b, c]) / 16


def _verify(gray, top, slope, width, band):
    x, y, size, ratio, _ = top
    # The narrow top should interrupt an exposed background. A continuation
    # of either the neck or a wider bar can indicate a tower or a shelf.
    def cut(rows):
        z = rows[:, None] * size
        sites = x + z * slope + np.linspace(-0.75, 0.75, 9) * size
        return _sample(gray, sites, y + z).mean(0)

    above = cut(np.linspace(-0.6, 0, 7))
    stem = cut(np.linspace(0.2, ratio - 0.1, 10))
    drop = above[4] - stem[4]
    if drop < 26 or min(abs(above[[0, -1]] - stem[[0, -1]])) > 0.4 * drop:
        return False
    # A band on a cylinder can wrap around one edge. At the opposite
    # edge require a strip of visible dark glass, bounded on both sides.
    a, b, _ = band
    z = np.linspace(a, b, 12)[1:-1, None]
    sites = x + (z - y) * slope + np.linspace(-0.7, 0.7, 15) * width
    profile = _sample(gray, sites, z).mean(0)
    core = profile[6:9].mean()
    for flank in (profile, profile[::-1]):
        if min(core, flank[0]) - flank[2:4].min() > 14:
            return True
    return False


def _parts(gray, top, slope, width, band):
    """Preserve measured positions in the common image coordinate frame."""
    x, y, size, ratio, _ = top
    neck = y + ratio * size
    a, b, foot = band
    shoulder = neck + size

    def outline(heights, half_widths):
        left = x + slope * (np.asarray(heights) - y)
        l = np.column_stack([left - half_widths, heights])
        r = np.column_stack([left + half_widths, heights])
        return np.clip(np.vstack([l, r[::-1]]) + 0.5, 0, gray.shape[::-1])

    shell = outline(
        [y, neck, shoulder, foot - width * 0.08, foot],
        np.array([size * 0.5, size * 0.5, width * 0.5, width * 0.5, width * 0.4]),
    )
    parts = [
        ("bottle", shell),
        ("bottle_neck", outline([y, neck], size * 0.5)),
        ("bottle_label", outline([a, b], width * 0.39)),
    ]
    # Do not assume a closure. Require a separate edge across the neck.
    z = np.linspace(0.47, min(ratio - 0.3, 1.20), 12)[:, None] * size
    along = x + slope * z + np.linspace(-0.3, 0.3, 7) * size
    edge = _sample(gray, along, y + z + 0.2 * size) - _sample(
        gray, along, y + z - 0.2 * size
    )
    k = abs(edge.mean(1)).argmax()
    if 0 < k < len(z) - 1 and abs(edge[k].mean()) > 22 and (
        edge[k].std() < 0.5 * abs(edge[k].mean())
    ):
        cap = outline([y, y + z[k, 0]], 0.5 * size)
        parts.append(("bottle_cap", cap, 1))
    return parts


def propose(gray):
    """Emit independently selectable upright bottles and their measured parts."""
    gray = gray.astype("f")
    candidates = []
    for top in _tops(gray):
        fit, slope, width = _flanks(gray, top)
        if fit < 0.5 or not 1.7 < width / top[2] < 3.1:
            continue
        band = _band(gray, top, slope, width)
        if band is None or not _verify(gray, top, slope, width, band):
            continue
        score = float(0.5 * (fit + top[-1]))
        candidates.append((score, top, slope, width, band))
    accepted = []
    for score, top, slope, width, band in sorted(candidates, key=lambda q: -q[0]):
        center = np.array([top[0], (band[-1] + top[1]) / 2])
        if any(np.linalg.norm(center - c) < 0.8 * width for c in accepted):
            continue
        accepted.append(center)
        yield score, _parts(gray, top, slope, width, band)
