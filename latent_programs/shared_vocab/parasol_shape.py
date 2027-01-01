"""Open parasols seen nearly face-on, including studio umbrellas on stands.

Two independent paths measure radiating seams or a supported, foreshortened
octagon. Neither path depends on other canopies, a person or a scene label.
"""

from functools import lru_cache

import cv2 as cv
import numpy as np

from .seat_shape import read


@lru_cache(None)
def kernel():
    yy, xx = np.mgrid[-11:12, -11:12]
    a = np.arctan2(yy, xx)
    r = np.hypot(yy, xx)
    m = np.clip(np.minimum(r - 1.5, 11 - r), 0, 1)
    return tuple(
        (f * m).astype("f") for f in (np.cos(2 * a), np.sin(2 * a), np.ones_like(a))
    )


def peaks(g):
    # Tangential changes dominate near the junction.
    for w in (24, 44, 72):
        ratio = 12 / w
        im = cv.resize(
            g,
            (round(g.shape[1] * ratio), round(len(g) * ratio)),
            interpolation=cv.INTER_AREA,
        )
        gx = cv.Sobel(im, cv.CV_32F, 1, 0, scale=0.25)
        gy = cv.Sobel(im, cv.CV_32F, 0, 1, scale=0.25)
        m = gx * gx + gy * gy
        den = 200 + m
        cs, sn, ones = kernel()

        def conv(a, k):
            return cv.filter2D(a, -1, k, borderType=cv.BORDER_CONSTANT)

        support = conv((gy * gy - gx * gx) / den, cs) - conv((2 * gx * gy) / den, sn)
        total = conv(m / den, ones)
        score = support / (total + 30)
        y, x = np.where(
            (score > 0.265) & (score == cv.dilate(score, np.ones((7, 7), "u1")))
        )
        for a, b in zip(y, x):
            if min(a, b, len(im) - a - 1, im.shape[1] - b - 1) < 5:
                continue
            yield (
                score[a, b],
                (b + 0.5) * g.shape[1] / im.shape[1],
                (a + 0.5) * len(g) / len(im),
                w,
            )


T = np.arange(96) * np.pi / 48


def spokes(g, anchors):
    s, x, y, w = anchors.T
    # sample in polar coordinates
    rr = w[:, None, None] * np.linspace(0.24, 1.02, 15)[None, None, :]
    xx = x[:, None, None] - 0.5 + np.cos(T)[None, :, None] * rr
    yy = y[:, None, None] - 0.5 + np.sin(T)[None, :, None] * rr
    profile = read(g, xx, yy).astype("f")
    # Changes at ribs should continue for several rings.
    diff = np.roll(profile, 2, 1) - np.roll(profile, -2, 1)
    change = np.diff(profile, axis=2)
    signal = np.clip(diff / 18, -1, 1).mean(2)
    strength = np.abs(signal)
    maxima = (
        (strength >= np.roll(strength, 1, 1))
        & (strength > np.roll(strength, -1, 1))
        & (strength > 0.55)
    )
    spokes = maxima.sum(1)
    runs = np.maximum(
        np.max(strength.reshape(-1, 8, 12), 2), np.roll(strength[:, ::12], -1, axis=1)
    )
    coverage = runs.min(1)
    score = runs.mean(1)
    constant = np.abs(change).mean((1, 2))
    angular = np.abs(diff).mean((1, 2))
    contour = np.abs(np.fft.rfft(signal, axis=1))
    high = contour[:, 4:18].max(1)
    star = contour[:, 4:18].argmax(1) + 4
    low = contour[:, 1:4].max(1)
    for i in range(len(s)):
        yield (
            anchors[i],
            np.array(
                [
                    s[i],
                    spokes[i],
                    coverage[i],
                    score[i],
                    constant[i],
                    angular[i],
                    high[i],
                    star[i],
                    low[i],
                ]
            ),
        )


def rim(g, q):
    """Find a shared outer edge without cutting through continuing panels."""
    _, x, y, w = q
    rr = np.arange(3, 2.7 * w)
    xx = x - 0.5 + np.cos(T)[:, None] * rr
    yy = y - 0.5 + np.sin(T)[:, None] * rr
    vals = read(g, xx, yy).astype("f")
    delta = abs(vals[:, 3:] - vals[:, :-3])
    rad = np.zeros((len(rr),))
    for k in range(round(0.87 * w), round(min(2.5 * w, min(g.shape) * 0.6))):
        f = delta[:, k - 6 : k + 1]
        strong = np.clip(f.max(1) / 42, 0, 1)
        mid = vals[:, 3 : k - 5]
        stable = np.mean(np.std(mid, 1))
        rad[k] = strong.mean() - 0.4 * min(1, stable / 40)
    return rr[rad.argmax()], rad.max()


def radial(gray):
    anchors = np.array(list(peaks(gray)))
    if len(anchors) == 0:
        return
    for q, z in spokes(gray, anchors):
        alignment, count, weakest, mean, along, across, periodicity, cycles, broad = z
        # Alternating fabric panels have little variation along each ray.
        # Narrow ribs create two edges and a faster angular oscillation.
        panels = (
            alignment > 0.5
            and count >= 7
            and weakest > 0.45
            and mean > 0.78
            and across > 5 * along
        )
        ribs = (
            alignment > 0.30
            and cycles >= 7
            and periodicity > 16
            and mean > 0.76
            and across > 2 * along
            and count >= 12
            and weakest > 0.36
        )
        if not (panels or ribs):
            continue
        _, x, y, w = q
        r, edge = rim(gray, q)
        if r < 1.13 * w or min(x, y, gray.shape[1] - x, len(gray) - y) < 0.78 * r:
            continue
        clear_outline = edge > 0.58 and alignment > 0.46
        repeating_ribs = (
            ribs and edge > 0.60 and periodicity > 19 and broad < 0.5 * periodicity
        )
        smooth_panels = panels and edge > 0.24 and count >= 11 and along < 4
        if not (clear_outline or repeating_ribs or smooth_panels):
            continue
        a = T[::8]
        poly = np.stack([x + r * np.cos(a), y + r * np.sin(a)], 1)
        yield (
            float(0.5 * (edge + alignment)),
            [("umbrella", np.clip(poly, 0, gray.shape[::-1]))],
        )


def shafts(g):
    """Find thin, continuous uprights of either contrast polarity."""
    mid = g[:, 2:-2]
    m = cv.max(
        cv.subtract(cv.min(g[:, 4:], g[:, :-4]), mid),
        cv.subtract(mid, cv.max(g[:, 4:], g[:, :-4])),
    )
    strong = cv.boxFilter(cv.min(m, 45), -1, (1, 9))
    c = (
        (strong > 13) & (m > 9) & (strong == cv.dilate(strong, np.ones((1, 5), "u1")))
    ).view("u1")
    peak = cv.morphologyEx(
        cv.morphologyEx(c, cv.MORPH_CLOSE, np.ones((4, 1), "u1")),
        cv.MORPH_OPEN,
        np.ones((11, 1), "u1"),
    )
    _, _, stats, _ = cv.connectedComponentsWithStats(peak)
    x, y, w, h, _ = stats[1:].T
    ok = (h >= 11) & (h > 4 * w) & (y > 17) & (x >= 9) & (x < g.shape[1] - 11)
    return np.stack([x[ok] + 2 + (w[ok] - 1) * 0.5, y[ok] - 1, h[ok]], 1)


def octagon(g, a):
    """Test top and bottom arcs and flanks at scales set by the shaft."""
    x, y, h = a.T
    rr = np.arange(18, 70, 2)
    d = np.broadcast_to(rr[None, :], (len(a), len(rr)))
    k, j = np.where(
        (d < 1.9 * h[:, None]) & (d > h[:, None] * 0.65) & (d < 1.2 * y[:, None])
    )
    if not len(k):
        return
    X = x[k, None]
    Y = y[k, None]
    D = rr[j, None]
    f = np.linspace(-0.48, 0.48, 23)
    edge = np.maximum(1.4, 0.06 * D)
    H = 0.82 * D
    xx = X + f * D
    top = Y - H + H * (0.6 * f * f + 0.6 * np.maximum(abs(f) - 0.31, 0))
    bot = Y - H * (0.6 * f * f + 0.6 * np.maximum(abs(f) - 0.31, 0))
    middle = read(g, xx, Y - H * 0.5).astype("f")
    up = read(g, xx, top - edge) - read(g, xx, top + edge).astype("f")
    down = read(g, xx, bot + edge) - read(g, xx, bot - edge).astype("f")
    inside = read(
        g,
        X[:, :, None] + np.linspace(-0.32, 0.32, 10)[None, None, :] * D[:, :, None],
        Y[:, :, None] - H[:, :, None] * np.linspace(0.16, 0.84, 9)[None, :, None],
    ).astype("f")
    noise = inside.std((1, 2))
    for sign in [1, -1]:
        side = np.minimum(
            *[
                (
                    read(g, X + s * D * 0.58, Y - H * np.linspace(0.26, 0.74, 12)).mean(
                        1
                    )
                    - middle.mean(1)
                )
                * sign
                for s in (-1, 1)
            ]
        )
        high = (sign * up > 10).mean(1)
        low = (sign * down > 10).mean(1)
        for i in np.where((high > 0.68) & (low > 0.65) & (side > 15) & (noise < 12))[0]:
            yield (
                (X[i, 0], Y[i, 0], D[i, 0], h[k[i]]),
                np.array([high[i], low[i], side[i], noise[i]]),
            )


def inclined(g, x, y, d):
    """Reject rectangular objects on posts by checking diagonal edge normals."""
    h = 0.82 * d
    t = np.arange(64) * np.pi / 32
    dx = np.cos(t)[:, None]
    dy = np.sin(t)[:, None]
    scale = np.linspace(0.35, 0.65, 10)[None, :]
    xx = x + d * dx * scale
    yy = y - 0.5 * h + h * dy * scale
    sx = (read(g, xx + 1, yy).astype("f") - read(g, xx - 1, yy)) * np.sign(dx)
    sy = (read(g, xx, yy + 1).astype("f") - read(g, xx, yy - 1)) * np.sign(dy)
    w = np.abs(dx * dy) > 0.30
    strength = (np.maximum(np.minimum(sx, sy), np.minimum(-sx, -sy)) * w).max(1)
    return np.mean(strength > 11) / np.mean(w), np.mean(
        np.clip(strength / 30, 0, 1)
    ) / np.mean(w)


def upright(gray):
    a = shafts(gray)
    if not len(a):
        return
    for (x, y, d, h), s in octagon(gray, a):
        # Require both flanking samples to come from inside the photograph.
        if min(x, gray.shape[1] - 1 - x) < 0.58 * d:
            continue
        # A broad sign post can look like a shaft after smoothing. Require
        # most of its contrast to appear at the measured one-pixel radius.
        strip = read(
            gray, x + np.arange(-2, 3)[None, :], y + np.arange(h)[:, None]
        ).mean(0)
        core = abs(strip[2] - strip[[1, 3]].mean())
        full = abs(strip[2] - strip[[0, 4]].mean())
        if core < 0.5 * full or core < 10:
            continue
        fraction, quality = inclined(gray, x, y, d)
        if fraction < 0.85 or quality < 0.75:
            continue
        phi = np.arange(8) * np.pi / 4
        canopy = np.stack(
            [x + 0.5 + 0.5 * d * np.cos(phi), y + 0.5 + 0.41 * d * (np.sin(phi) - 1)], 1
        )
        pole = np.array(
            [[x - 0.25, y], [x + 1.25, y], [x + 1.25, y + h], [x - 0.25, y + h]]
        )
        yield (
            float((quality + s[0] + s[1]) / 3),
            [
                ("umbrella", np.clip(canopy, 0, gray.shape[::-1])),
                ("umbrella_shaft", np.clip(pole, 0, gray.shape[::-1])),
            ],
        )


def propose(gray):
    """Yield a canopy and any supported shaft in unpadded 160-pixel coordinates."""
    if min(gray.shape) < 18:
        return
    seen = []
    for score, family in sorted([*radial(gray), *upright(gray)], key=lambda r: -r[0]):
        poly = family[0][1]
        point = poly.mean(0)
        if any(np.linalg.norm(point - p) < 0.4 * np.ptp(poly[:, 0]) for p in seen):
            continue
        seen.append(point)
        yield score, family
