"""Round citrus in clusters with consistent lighting and independently measured rims."""

import cv2 as cv
import numpy as np

angles = np.arange(24) * np.pi / 12
unit = np.stack((np.cos(angles), np.sin(angles)), axis=1).astype("f")
rad = np.array([0.15, 0.36, 0.57, 0.73, 0.84, 0.95, 1.08, 1.21, 1.36], "f")
rays = rad[:, None, None] * unit
lin = np.c_[
    np.ones(96), rays[:4].reshape(96, -1), np.repeat(np.sqrt(1 - rad[:4] ** 2), 24)
]
project = np.linalg.pinv(lin).astype("f")
lin = lin.astype("f")


def peaks(rgb):
    """Compare edge strength around an annulus to the area it encloses."""
    h, w = rgb.shape[:2]
    colors = cv.cvtColor(rgb, cv.COLOR_RGB2HSV)
    hue, s, v = cv.split(colors)
    warm = ((hue >= 5) & (hue <= 28) & (s >= 93) & (v >= 64)).astype("f")
    if warm.sum() < 220:
        return
    # Restrict the citrus class to areas with some warm chroma.
    # Color cannot create a candidate without a closed edge.
    cov = cv.blur(warm, (7, 7))
    if np.count_nonzero(cov > 0.59) < 100:
        return
    r, g, b = cv.split(rgb)
    z = 0.42 * r.astype("f") + 0.22 * g.astype("f") + 0.36 * (255.0 - b.astype("f"))
    z = cv.GaussianBlur(z, (3, 3), 0.67)
    grad = np.clip(
        cv.magnitude(cv.Sobel(z, -1, 1, 0), cv.Sobel(z, -1, 0, 1)) / 140, 0, 1
    )
    lum = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    grad = np.maximum(
        grad,
        np.clip(
            cv.magnitude(cv.Sobel(lum, cv.CV_32F, 1, 0), cv.Sobel(lum, cv.CV_32F, 0, 1))
            / 230,
            0,
            1,
        ),
    )
    spots = []
    for rr in (4.2, 5.3, 6.6, 8.2, 10.2, 12.7, 15.8, 19.6, 24.4):
        if 2 * rr > min(h, w):
            break
        k = round(rr * 1.2) * 2 + 1
        cover = cv.blur(warm, (k, k))
        if cover.max() < 0.52:
            continue
        u = np.arange(-(k // 2), k // 2 + 1) / rr
        dist = np.hypot(u, u[:, None])
        a = np.clip(1 - abs(dist - 1) * 4, 0, 1)
        b = dist < 0.72
        kernel = (a / a.sum() - b / b.sum()).astype("f")
        flux = cv.filter2D(grad, -1, kernel)
        f = flux * cover
        f[: int(0.55 * rr)] = 0
        f[-int(0.55 * rr) :] = 0
        f[:, : int(0.55 * rr)] = 0
        f[:, -int(0.55 * rr) :] = 0
        y, x = np.where(
            (f > 0.084)
            & (cover > 0.52)
            & (cv.dilate(f, np.ones((round(rr * 0.3) * 2 + 1,) * 2, "u1")) == f)
        )
        if len(y):
            spots.append(np.stack([x, y, np.full(len(y), rr), f[y, x]], 1))
    if not spots:
        return
    a = np.vstack(spots)
    return a[np.argsort(-a[:, 3])[:140]]


def feats(rgb, a):
    """Fit an offset, two light gradients and spherical falloff per channel."""
    coords = (a[:, None, None, :2] + a[:, None, None, 2:3] * rays).astype("f")
    v = (
        cv.remap(
            rgb,
            coords.reshape(-1, 24, 2),
            None,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        .reshape(-1, 9, 24, 3)
        .astype("f")
    )
    flat = v[:, :4].reshape(-1, 96, 3)
    weights = project @ flat
    resid = np.abs(flat - lin @ weights).mean((1, 2))
    dx, dy, dome = np.mean(weights[:, 1:], 2).T
    center = flat.mean(1)
    red, green, blue = center.T
    hue = (green - blue) / np.maximum(red - blue, 10)
    light = red - blue
    rim = np.linalg.norm(v[:, 6:8] - v[:, 3:5], axis=3).max(1)
    closure = np.clip(rim / 52, 0, 1).mean(1)
    smooth = np.abs(v[:, 2:4] - np.roll(v[:, 2:4], 1, axis=2)).mean((1, 2, 3))
    return np.c_[a, resid, dx, dy, dome, hue, light, closure, smooth]


def candidates(rgb):
    a = peaks(rgb)
    if a is not None:
        return feats(rgb, a)
    return np.empty((0, 12))


def pack(z):
    """Keep distinct comparable domes where at least one has two neighbors."""
    x, y, r, fit, resid, dx, dy, dome, hue, light, closing, smooth = z.T
    mag = np.hypot(dx, dy)
    quality = fit * closing / (1 + resid / 10 + smooth / 10)
    confidence = np.clip(dome / 70 + 0.6, 0, 1) * np.clip(mag / 10 + 0.46, 0, 1)
    score = quality * confidence
    valid = (
        (fit > 0.10)
        & (dome > 10)
        & (resid < 10)
        & (hue > 0.28)
        & (hue < 0.885)
        & (light > 90)
        & (closing > 0.58)
        & (smooth < 11)
        & (score > 0.066)
    )
    if valid.sum() < 3:
        return []
    z = z[valid]
    score = score[valid]
    x, y, r, fit, resid, dx, dy, dome, hue, light, closing, smooth = z.T

    def delta(u):
        return np.abs(u - u[:, None])

    dist = np.hypot(delta(x), delta(y)) / (r[:, None] + r)
    close = (
        (dist > 0.79)
        & (dist < 1.58)
        & (delta(np.log(r)) < 0.47)
        & (delta(hue) < 0.12)
        & (delta(light) < 40)
    )
    strength = score * (1 + 0.3 * np.sqrt((close * score).sum(1))) * np.sqrt(r)
    order = np.lexsort((x, y, r, -strength))
    indices = []
    for j in order:
        if all(dist[j, k] > 0.76 for k in indices):
            indices.append(j)
    close = close[indices][:, indices]
    mark = close.sum(1) >= 2
    if not mark.any():
        return []
    chosen = np.array(indices)[mark | close[mark].any(0)]
    return np.c_[z, score][chosen]


def consistent(z):
    """Common lighting direction helps disambiguate unrelated bright spots."""
    if len(z) < 3:
        return False
    dx, dy, dome, hue, closure, score = z.T[[5, 6, 7, 8, 10, 12]]
    mag = np.hypot(dx, dy)
    coherence = abs(np.mean((dx + 1j * dy) / np.maximum(mag, 1)))
    return bool(
        closure.mean() > 0.83
        and coherence > 0.63
        and dome.mean() > 30
        and mag.mean() > 20
        and score.mean() > 0.105
        and hue.std() < 0.07
        and 0.38 < hue.mean() < 0.83
    )


def rectangularity(rgb, z):
    """Measure excess agreement modulo right angles near the measured rims.

    Shaded squares can also satisfy the interior curvature model. Rotate each
    gradient phase fourfold so parallel and perpendicular edges reinforce.
    """
    g = cv.GaussianBlur(cv.cvtColor(rgb, cv.COLOR_RGB2GRAY), (3, 3), 0.69)
    dx = cv.Sobel(g, cv.CV_32F, 1, 0)
    dy = cv.Sobel(g, cv.CV_32F, 0, 1)
    xy = (
        z[:, None, None, :2]
        + z[:, None, None, 2:3] * np.linspace(0.89, 1.6, 8)[:, None, None] * unit
    ).astype("f")

    def sample(g):
        return cv.remap(
            g,
            xy.reshape(-1, 24, 2),
            None,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        ).reshape(xy.shape[:-1])

    grad = sample(dx) + 1j * sample(dy)
    weights = np.abs(grad) ** 2
    vote = (grad / (1 + abs(grad))) ** 4
    return np.abs((vote * weights).sum() / max(1, weights.sum()))


RULE = "neighboring citrus domes with coherent gradients and closed edges"


def detect(gray, image=None):
    """Emit separate editable dodecagons. The gradients and colors are discarded."""
    if image is None or min(gray.shape) < 24:
        return []
    scale = max(gray.shape) / max(image.shape[:2])
    if min(image.shape[:2]) * scale < 1:
        return []
    rgb = cv.resize(image, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    if rgb.shape[:2] != gray.shape:
        rgb = cv.resize(image, gray.shape[::-1], interpolation=cv.INTER_AREA)
    spots = pack(candidates(rgb))
    if not consistent(spots) or rectangularity(rgb, spots) > 0.26:
        return []
    found = []
    for spot in spots:
        x, y, r = spot[:3]
        dx, dy = spot[5:7]
        # The strongest response often lies toward a highlight. Estimate the
        # center behind that lobe and extend the contour to its outer flank.
        direction = np.array([dx, dy]) / max(np.hypot(dx, dy), 30)
        c = np.array([x, y]) + 0.5 - 0.24 * r * direction
        outline = np.clip((c + 1.30 * r * unit[::2]) / gray.shape[::-1], 0, 1)
        found.append(
            (
                float(spot[-1]),
                [("orange", outline)],
                RULE,
                {
                    "method": "RGB radial edge and curvature",
                    "supported_candidates": len(spots),
                },
            )
        )
    return found
