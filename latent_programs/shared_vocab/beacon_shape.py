"""Resolve stop lights from the illuminated aperture outward.

At night the plate can disappear in bloom, leaving a bright core with a
chromatic halo. Demand an elevated, distributed row of similar sources.
In daylight require two actual circular depressions aligned below the lens.
"""

import cv2 as cv
import numpy as np

DAY = "active aperture above two aligned recessed lenses"
NIGHT = "row of separated bright cores with radial stop-light halos"


def _disks(image):
    """Separate a daytime disk from a white core enclosed by a saturated halo."""
    r, g, b = cv.split(image)
    red = cv.subtract(r, cv.max(g, b))
    mask = cv.bitwise_and(cv.inRange(red, 76, 255), cv.inRange(r, 171, 255))
    if cv.countNonZero(mask) < 3:
        return
    bright = cv.inRange(cv.min(g, r), 203, 255)
    bright &= cv.dilate(mask, None, iterations=4)
    angles = np.arange(16) * np.pi / 8
    for mode, bw in enumerate([mask, bright]):
        _, _, stats, ct = cv.connectedComponentsWithStats(bw)
        _, _, w, h, area = stats.T
        x, y = ct.T
        d = (area * 4 / np.pi) ** 0.5
        ok = (
            (w >= 2)
            & (h >= 2)
            & (w <= 39)
            & (h <= 39)
            & (w >= 0.54 * h)
            & (w <= 1.87 * h)
            & (area >= 0.44 * w * h)
            & (y < image.shape[0] * 0.83)
            & (x > d)
            & (y > d)
            & (y < len(r) - d)
            & (x < r.shape[1] - d)
        )
        ok[0] = False
        if not np.any(ok):
            continue
        x, y, d = x[ok], y[ok], d[ok]
        if len(x) > 256:
            continue
        t = np.array([0.2, 0.4, 0.55, 0.7, 1.0, 1.3])[None, :, None] * d[:, None, None]
        a = (
            np.rint(x[:, None, None] + t * np.cos(angles))
            .astype("i4")
            .clip(0, r.shape[1] - 1)
        )
        b = (
            np.rint(y[:, None, None] + t * np.sin(angles))
            .astype("i4")
            .clip(0, len(r) - 1)
        )
        z = red[b, a]
        if mode:
            s = np.max((z[:, 2:5] >= 96).mean(2), axis=1)
            u = np.sort(z[:, 2:5].mean(1), axis=1)[:, 4]
            keep = (s >= 0.80) & (u > 80) & (d >= 1.9)
        else:
            rr = r[b, a]
            s = np.mean(rr[:, :2], axis=(1, 2)) - np.mean(rr[:, 3:5], axis=(1, 2))
            u = np.mean(z[:, :2], axis=(1, 2)) - np.mean(z[:, 4:6], axis=(1, 2))
            keep = (
                (s > 62)
                & (u > 60)
                & (rr[:, :2].max((1, 2)) > 210)
                & (d >= 4)
                & (y < 0.68 * len(r))
            )
        for i in np.flatnonzero(keep):
            yield mode, x[i], y[i], d[i], s[i], u[i]


def _row(spots, w, h):
    # Require three supported sources and separated baselines. This
    # excludes most paired vehicle lights and tightly packed decorations.
    strong = []
    for x, y, d, s, u in spots:
        if any(
            abs(x - a) > max(6 * max(d, c), 0.1 * w)
            and abs(y - b) < 0.23 * abs(x - a)
            and 0.45 < c / d < 2.2
            and max(u, v) > 90
            for a, b, c, t, v in spots
        ):
            strong.append((x, y, d, s, u))
    if len(strong) < 2:
        return
    high = min(y for x, y, d, s, u in strong)
    row = [r for r in strong if r[1] <= high + min(0.06 * h, 0.08 * w)]
    # A larger, higher foreground signal can support a pair of distant ones.
    high_signals = [
        r for r in spots if r[1] < high and r[4] > 105 and r[3] == 1.0 and r[2] > 7
    ]
    if (
        len(row) + bool(high_signals) < 3
        or max(x for x, *_ in row) - min(x for x, *_ in row) < 0.20 * w
    ):
        return
    # A pair of tail lamps and a distant glint also give three
    # components. Test spacing when this is the only row in evidence.
    if len(row) == 3 and not high_signals:
        gaps = np.diff(sorted(x for x, *_ in row))
        if gaps.max() > 2 * gaps.min():
            return
    if max(x[2] for x in row) < 3:
        return
    for x, y, d, s, u in row + high_signals:
        yield x, y, d, s


def _recesses(image, x, y, d):
    # Lens-normalized axes. Compare possible common spacings and slants.
    M = np.array([[d / 16, 0, x - 40 * d / 16], [0, d / 16, y - 32 * d / 16]])
    img = cv.warpAffine(
        image,
        M,
        (81, 97),
        flags=cv.WARP_INVERSE_MAP | cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    )
    g = img.mean(2)
    body = g[43:79, 34:47]
    if body.mean() > 43 or body.std() > 33 or g[19:23, 35:46].mean() > 121:
        return
    if img[27:38, 35:46, 0].std() > 40:
        return
    xp, yp = np.meshgrid(np.arange(-7, 8), np.arange(-7, 8))
    radius = np.hypot(xp, yp)
    k, a = np.meshgrid([13, 15, 17, 19, 21], [-2, 0, 2])
    ys = 32 + k.ravel()[:, None] * np.arange(1, 3)
    xs = 40 + a.ravel()[:, None] * np.arange(1, 3)
    vals = g[ys[:, :, None, None] + yp, xs[:, :, None, None] + xp]
    inner = vals[:, :, radius < 5]
    blank = inner.mean(-1)
    edge = vals[:, :, radius > 6.5].mean(-1) - blank
    # A slot can be dark along one axis. Each lens should have raised
    # support on both axes and look similar to its partner.
    r = vals[:, :, xp > 5].mean(-1) - blank
    l = vals[:, :, xp < -5].mean(-1) - blank
    up = vals[:, :, yp < -5].mean(-1) - blank
    down = vals[:, :, yp > 5].mean(-1) - blank
    relief = np.minimum(r, l) + np.minimum(up, down)
    dark = vals - vals.mean((2, 3), keepdims=True)
    corr = (dark[:, 0] * dark[:, 1]).mean((1, 2)) / (
        np.prod(dark.std((2, 3)), axis=1) + 8
    )
    ok = (
        (blank.max(1) < 26)
        & (inner.std(-1).max(1) < 14)
        & (relief.min(1) > 8)
        & (edge.min(1) > 10)
        & (corr > 0.16)
    )
    if not ok.any():
        return
    j = np.argmax(np.where(ok, corr, -1))
    return float(corr[j]), float(k.ravel()[j]), float(a.ravel()[j])


def _head(size, x, y, d, width, height):
    offset = np.array([x + 0.5, y + 0.5])
    box = (
        offset
        + np.array([[-0.5, 0], [0.5, 0], [0.5, 1], [-0.5, 1]]) * [width, height]
        - [0, 0.46 * width]
    )
    theta = np.arange(8) * np.pi / 4
    lens = offset + np.column_stack([np.cos(theta), np.sin(theta)]) * d / 2
    # Keep only the housing if rounding could collapse the core.
    parts = [("traffic_light", np.clip(box / size, 0, 1))]
    if d * 256 / max(size) >= 1.5:
        parts.append(("signal_lens", np.clip(lens / size, 0, 1)))
    return parts


def detect(gray, image=None):
    if image is None or min(gray.shape) < 32 or image.ndim != 3 or image.shape[2] != 3:
        return []
    if max(image.shape[:2]) > 720:
        scale = 720 / max(image.shape[:2])
        image = cv.resize(image, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    h, w = image.shape[:2]
    size = np.array([w, h])
    seeds = list(_disks(image))
    rows = list(_row([q[1:] for q in seeds if q[0]], w, h))
    found = []
    for x, y, d, s in rows:
        # A distant source may resolve only its luminous cap.
        width = max(7, 2.0 * d) if d < 5 else 1.45 * d
        height = width * (1.15 if d < 5 else 2.55)
        parts = _head(size, x, y, d, width, height)
        found.append(
            (
                float(s),
                parts,
                NIGHT,
                {"method": "RGB aperture geometry", "ambiguous_housing": True},
            )
        )
    if rows:
        return found
    for m, x, y, d, s, u in seeds:
        if m:
            continue
        fit = _recesses(image, x, y, d)
        if fit is None:
            continue
        score, spacing, slant = fit
        width = d * 1.78
        height = width + 2 * spacing * d / 16
        parts = _head(size, x, y, d, width, height)
        found.append(
            (
                score,
                parts,
                DAY,
                {"method": "RGB aperture geometry", "spacing": spacing, "slant": slant},
            )
        )
    return found
