"""Upright luggage with a telescoping handle.

The rails span a region of visible background. A bridge closes one end and
a substantially wider, tall case closes the other. All coordinates are in
the input gray image (unpadded, 160 pixels on its long side).
"""

import cv2 as cv
import numpy as np

from .seat_shape import read


def rails(g):
    """Pair narrow ridges that span a common interval and end together."""
    if min(g.shape) < 12:
        return None
    a = g[:, 2:-2]
    m = cv.subtract(cv.min(g[:, :-4], g[:, 4:]), a)
    strong = cv.boxFilter(cv.min(m, 72), -1, (1, 5), borderType=cv.BORDER_CONSTANT)
    # A rail is a thin ridge with two clearly visible adjacent sides.
    peaks = (
        (strong >= 12)
        & (strong == cv.dilate(strong, np.ones((1, 3), "u1")))
        & (m >= 10)
    )
    r = cv.morphologyEx(peaks.view("u1"), cv.MORPH_CLOSE, np.ones((3, 1), "u1"))
    r = cv.morphologyEx(r, cv.MORPH_OPEN, np.ones((5, 1), "u1"), anchor=(0, 2))
    _, _, stats, _ = cv.connectedComponentsWithStats(r)
    x, y, w, h, n = stats[1:].T
    keep = (h >= 5) & (h >= w * 3) & (n <= h * 2.5)
    if keep.sum() < 2:
        return None
    x = x[keep] + 2 + (w[keep] - 1) * 0.5
    y = y[keep]
    h = h[keep]
    dx = x - x[:, None]
    u = np.maximum(y, y[:, None])
    b = np.minimum(y + h, (y + h)[:, None])
    span = b - u
    mask = (
        (dx >= 3)
        & (dx <= 16)
        & (span >= 5)
        & (span >= 1.4 * dx)
        & (span <= 7 * dx)
        & (abs(y[:, None] - y) <= span * 0.75 + 1)
        & (abs(h[:, None] + y[:, None] - h - y) <= span * 0.7 + 1)
        & (b + dx * 2 < len(g))
        & (u > 0)
    )
    i, j = np.where(mask)
    if not len(i):
        return None
    return np.stack([x[i], x[j], u[i, j], b[i, j]], 1)


def shears(g, tilts=(0, -0.15, 0.15)):
    """Shear the image only for rail search. Verify on the original pixels."""
    h, w = g.shape
    for t in tilts:
        off = max(0, t * (h - 1))
        image = (
            g
            if t == 0
            else cv.warpAffine(
                g,
                np.array([[1.0, -t, off], [0, 1, 0]]),
                (w + int(abs(t) * h + 1), h),
                flags=cv.INTER_LINEAR,
                borderMode=cv.BORDER_REPLICATE,
            )
        )
        rods = rails(image)
        if rods is not None:
            yield t, off, rods


def measurements(g, t, off, rs):
    # Sample at shaft spacing, irrespective of perspective shear.
    x, z, u, b = rs.T
    c = (x + z) / 2 - off
    d = z - x

    def bands(y, f):
        xx = c[:, None] + d[:, None] * np.array(f)
        return read(g, xx[:, None, :] + t * y[:, :, None], y[:, :, None])

    shaft = bands(
        u[:, None] + (b - u - 1)[:, None] * np.linspace(0.1, 0.9, 12),
        [-1, -0.5, -0.1, 0, 0.1, 0.5, 1],
    ).astype("f")
    rail = shaft[:, :, [1, 5]]
    mid = shaft[:, :, 2:5].mean(2)
    flank = shaft[:, :, [0, 6]]
    diff = np.minimum(flank, mid[:, :, None]) - rail
    strength = diff.mean(1).min(1)
    consistency = (diff >= 12).mean(1).min(1)
    through = abs(mid[:, :, None] - flank).mean((1, 2))
    gap = mid.mean(1)
    noise = mid.std(1)
    yc = u[:, None] - np.linspace(1, 5, 5)
    grip = bands(yc, [-0.3, -0.1, 0.1, 0.3]).mean(2)
    cap = gap - grip.min(1)
    top = yc[np.arange(len(yc)), grip.argmin(1)]
    yc = b[:, None] + np.linspace(0.42, 2.6, 11) * d[:, None]
    body = bands(yc, [-1, -0.7, -0.5, -0.25, 0, 0.25, 0.5, 0.7, 1]).astype("f")
    widening = gap - body.mean(1).max(1)
    spread = body.std((1, 2))
    shoulder = flank.mean(1).min(1) - body.mean((1, 2))
    # Both rails must interrupt a similar background. The grip must close
    # across the entire gap. The shell must extend past both rail positions.
    supported = (
        (strength > 20)
        & (consistency >= 0.75)
        & (through < strength * 0.75)
        & (cap > 32)
        & (widening > 40)
        & (noise < 25)
        & (shoulder > 35)
        & (spread < widening * 0.45)
        & (top >= 1)
        & (b - u > d * 1.5)
    )
    for k in np.flatnonzero(supported):
        yield (
            (c[k], d[k], top[k], u[k], b[k], t),
            np.array([strength[k], gap[k], cap[k]]),
        )


def shell(g, params, stats):
    c, d, top, u, b, t = params
    _, gap, _ = stats
    # A slanted rail alone can shade one end of an apparent grip. Test
    # continuity across its middle as well as the mean contrast above.
    yc = np.arange(top, u)
    cross = read(g, c + yc[:, None] * t + d * np.linspace(-0.3, 0.3, 7), yc[:, None])
    if gap - cross.max(1).min() < 20:
        return
    dmax = min(len(g) - b - 1, d * 7)
    if dmax < d * 3:
        return
    # Search for the floor and two sides. Only the case directly below
    # the grip can explain a pair. Test for a continuation outside each edge.
    iy = np.arange(0, dmax + 1)
    ix = np.arange(-np.ceil(3 * d), np.ceil(3 * d) + 1)
    y = iy[:, None] + b
    image = read(g, c + ix[None, :] + t * y, y).astype("f")
    middle = image[:, abs(ix) < 0.85 * d]
    bottom = middle.mean(1)
    z = np.arange(int(2.9 * d), len(bottom) - 1)
    if not z.size:
        return
    jump = bottom[z + 1] - bottom[z - 2]
    k = (jump - 6 * np.abs(z / d - 4.7)).argmax()
    bot = len(image) if (jump[k] < 25 and b + dmax >= len(g) - 1) else z[k]
    column = image[int(0.9 * d) : bot - 1]
    surface = column[:, abs(ix) < 0.8 * d]
    variance = surface.std()
    edge = column[:, 3:] - column[:, :-3]
    flank = edge.mean(0) - 0.15 * edge.std(0)
    idx = ix[1:-2] + 0.5
    ii = np.flatnonzero((idx > 0.75 * d) & (idx < 2.8 * d))

    def side(f):
        result = f[ii] - np.abs(idx[ii] / d - 1.55) * 12
        m = ii[result.argmax()]
        return idx[m], f[m]

    right, R = side(flank)
    left, L = side((-edge.mean(0) - 0.15 * edge.std(0))[::-1])
    return np.array([left, right, L, R, bot, jump[k], variance, gap - surface.mean()])


def family(g, params, stats):
    edges = shell(g, params, stats)
    if edges is None:
        return
    left, right, l_contrast, r_contrast, height, base, noise, contrast = edges
    c, d, top, u, b, t = params
    width = left + right
    if not (
        min(l_contrast, r_contrast) > 40
        and (base > 17 or b + height >= len(g))
        and 1.15 * width <= height < 2.2 * width
        and width >= 2.3 * d
        and noise < 20
        and contrast > 65
    ):
        return
    if max(left, right) > 3 * min(left, right):
        return

    # A regular row of slats on top of a panel can pass all the tests
    # above. A third full-length rail on the same pitch rules it out.
    y = np.linspace(u + 0.5, b - 0.5, 12)
    x = c + t * y
    margin = min(0.4 * d, 2)
    repeated = []
    for pitch in (-1.5, 1.5):
        adjacent = x + pitch * d
        flank = np.minimum(read(g, adjacent - margin, y), read(g, adjacent + margin, y))
        ridge = flank.astype("f") - read(g, adjacent, y)
        repeated.append((ridge > 12).mean())
    if max(repeated) > 0.9 or min(repeated) > 0.5:
        return

    def poly(points):
        p = np.asarray(points, dtype=float)
        p[:, 0] += c + t * p[:, 1]
        return np.clip(p + 0.5, 0, g.shape[::-1])

    def rectangle(x0, x1, y0, y1):
        return poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])

    rad = 0.3 * d
    bottom = b + height
    case = poly(
        [
            (-left + rad, b),
            (right - rad, b),
            (right, b + rad),
            (right, bottom - rad),
            (right - rad, bottom),
            (-left + rad, bottom),
            (-left, bottom - rad),
            (-left, b + rad),
        ]
    )
    half = max(0.54, d * 0.08)
    grip = rectangle(-d / 2 - half, d / 2 + half, max(top - 0.6, u - 0.6 * d - 1), u)
    parts = [("suitcase", case), ("suitcase_handle", grip)]
    for x in [-d / 2, d / 2]:
        parts.append(("suitcase_rail", rectangle(x - half, x + half, u - 0.5, b)))
    score = (
        0.35 * min(l_contrast, r_contrast)
        + 0.3 * stats[0]
        + 0.2 * stats[2]
        + 0.15 * contrast
    )
    return float(score), parts


def propose(gray):
    """Yield a case and three editable attachments. Keep the opening clear."""
    # Test both contrast polarities, e.g. chrome rails on a darker background.
    found = []
    for g in (gray, 255 - gray):
        for t, off, rs in shears(g):
            for p, s in measurements(g, t, off, rs):
                f = family(g, p, s)
                if f is not None:
                    found.append(f)
    used = []
    for score, parts in sorted(found, key=lambda f: -f[0]):
        box = parts[0][1]
        center = box.mean(0)
        if any(
            (np.abs(center - other) < np.ptp(box, axis=0) * 0.6).all() for other in used
        ):
            continue
        used.append(center)
        yield score, parts
