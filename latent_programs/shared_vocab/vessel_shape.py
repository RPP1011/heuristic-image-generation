"""Measure the curved top, wall and lower support of shallow covered bowls."""

import cv2 as cv
import numpy as np


def template(k):
    y, x = np.mgrid[-6:9, -8:9].astype("f") / 6
    d = np.hypot(x, y / k)
    return cv.GaussianBlur((d <= 1).astype("f"), (3, 3), 0.58)


templates = [(k, template(k)) for k in (0.25, 0.48)]


def seeds(g):
    """Find light elliptical openings even if their contours remain open."""
    a = []
    for r in (7, 9, 12, 16, 21, 28, 37):
        s = 6 / r
        if min(g.shape) * s < 17:
            break
        z = cv.resize(g, None, fx=s, fy=s, interpolation=cv.INTER_AREA)
        for k, model in templates:
            f = cv.matchTemplate(z.astype("f"), model, cv.TM_CCOEFF_NORMED)
            if cv.minMaxLoc(f)[1] < 0.64:
                continue
            y, x = np.where((f > 0.64) & (f == cv.dilate(f, np.ones((7, 7), "u1"))))
            for i, j in zip(y, x):
                a.append(((j + 8.5) / s - 0.5, (i + 6.5) / s - 0.5, r, k, f[i, j]))
    return sorted(a, key=lambda row: -row[-1])[:32]


def measure(g):
    """Measure both sides of the lip, then fit the body independently.

    The lower edge must be present at both flanks and under the center.
    Each sample along the half ellipse votes once for a common depth.
    """
    z = seeds(g)
    if not z:
        return
    a = np.array(z)
    x, y, r, k, _match = a.T[:, :, None, None]
    u = np.linspace(-0.9, 0.9, 21)[None, None, :]
    v = np.sqrt(1 - u**2)

    def read(h, dx=u):
        xx, yy = np.broadcast_arrays(x + r * dx, y + r * h)
        return (
            cv.remap(
                g,
                xx.reshape(-1, 21).astype("f"),
                yy.reshape(-1, 21).astype("f"),
                cv.INTER_LINEAR,
                borderMode=cv.BORDER_REPLICATE,
            )
            .reshape(xx.shape)
            .astype("f")
        )

    edge = k * v
    delta = np.maximum(0.085, 1 / r)
    top = read(-edge + delta)
    bot = read(edge - delta)
    sky = read(-edge - delta)
    under = read(edge + delta)
    lower = read(edge + 2 * delta)
    crest = bot - under
    crown = top - sky

    def avg(q):
        return q.mean((1, 2))

    lip = avg(np.minimum(crest, crown))
    complete = avg((crest > 22) & (crown > 22))
    # Fit the second, deeper curve separately.
    h = np.arange(0.64, 1.21, 0.07)[None, :, None]
    foot = np.minimum(1, 1.14 * np.sqrt(np.maximum(0, 1 - (u * 1.1) ** 2)))
    a1 = read(h * foot - delta)
    a2 = read(h * foot + delta)
    descend = a1 - a2
    good = np.minimum(descend, 50)
    strength = good.mean(2)
    strength[(h[:, :, 0] - k[:, :, 0]) < 0.29] = -100
    j = strength.argmax(1)
    ii = np.arange(len(j))
    wall = descend[ii, j]
    base = wall.reshape(len(z), 3, 7).mean(2)
    return np.column_stack(
        [
            a,
            lip,
            complete,
            avg(crest),
            avg(crown),
            avg(bot),
            avg(under),
            avg(lower),
            h[0, j, 0],
            base.min(1),
            wall.mean(1),
            (wall > 10).mean(1),
            bot.std((1, 2)),
            top.std((1, 2)),
        ]
    )


def sides(rgb, z):
    """Check relative color and brightness at the rim, wall and support."""
    x, y, r, k = z[:, :4].T[:, :, None, None]
    h = z[:, 12, None, None]
    u = np.linspace(-0.82, 0.82, 17)[None, None, :]
    v = np.sqrt(1 - u**2)

    def read(f, dx=u):
        xx, yy = np.broadcast_arrays(x + r * dx, y + r * f)
        return (
            cv.remap(
                rgb,
                xx.reshape(-1, 17).astype("f"),
                yy.reshape(-1, 17).astype("f"),
                cv.INTER_LINEAR,
                borderMode=cv.BORDER_REPLICATE,
            )
            .reshape(len(z), -1, 17, 3)
            .astype("f")[:, 0]
        )

    delta = np.maximum(0.085, 1 / r)
    core = read(0)
    top = read(-k * v + delta)
    bot = read(k * v - delta)
    wall = read((0.45 * k + 0.55 * h) * v)
    sole = read(h * v + delta * 1.35)
    sky = read(-k * v - delta * 1.35)

    def chrom(a):
        return a - a.mean(2, keepdims=True)

    def uniform(a):
        return a.std(1).mean(1)

    def change(a, b):
        return np.linalg.norm(chrom(a).mean(1) - chrom(b).mean(1), axis=1)

    def stature(a):
        return np.linalg.norm(chrom(a).mean(1), axis=1)

    def rise(a, b):
        return (a - b).mean((1, 2))

    return np.column_stack(
        [
            z,
            uniform(chrom(core)),
            uniform(chrom(wall)),
            uniform(wall),
            change(bot, wall),
            change(wall, sole),
            change(top, sky),
            stature(wall),
            stature(top),
            rise(bot, wall),
            rise(wall, sole),
            rise(top, sky),
            rise(core, wall),
            uniform(core),
        ]
    )


def qualify(z):
    (
        _x,
        _y,
        _r,
        _k,
        _m,
        lip,
        complete,
        crest,
        crown,
        bot,
        _under,
        lower,
        _h,
        minimum,
        wall,
        support,
        noise,
        _spread,
        cc,
        cw,
        sw,
        shift,
        heel,
        back,
        c1,
        c2,
        step,
        fall,
        rise,
        depth,
        flat,
    ) = z.T
    base = (
        (support > 0.8)
        & (minimum > 12)
        & (wall > 16)
        & (lip > 20)
        & (complete > 0.4)
        & (fall > 16)
        & (rise > 19)
        & (bot > 85)
        & (cc < 12)
        & (cw < 13)
    )
    # A contrasting top on a smooth body must show another drop at the base.
    band = (
        (heel > 10)
        & (lower > 0.35 * bot)
        & (lower < 0.73 * bot)
        & (support > 0.89)
        & (crown < crest)
        & (shift > 40)
        & (sw < 22)
        & (noise < 19)
        & (step > 29)
        & (flat < 16)
        & (crest < 2 * step)
        & (step < 3 * fall)
    )
    # A similarly colored top and wall need strong separation from the
    # surroundings above and below, as in stacks of small ceramic bowls.
    tier = (
        (crown > 3 * crest)
        & (shift < 20)
        & (heel > 34)
        & (back > 50)
        & (c1 > 40)
        & (c2 > 46)
        & (step > 20)
        & (depth > 28)
        & (complete > 0.45)
    )
    return base & (band | tier)


def detect(gray, image=None):
    if image is None or min(gray.shape) < 24:
        return []
    if max(gray.shape) > 160:
        gray = cv.resize(
            gray,
            tuple(max(1, round(160 * v / max(gray.shape))) for v in gray.shape[::-1]),
            interpolation=cv.INTER_AREA,
        )
    a = measure(gray)
    if a is None:
        return []
    a = a[(a[:, 5] > 20) & (a[:, 6] > 0.4) & (a[:, 13] > 12) & (a[:, 15] > 0.8)]
    if not len(a):
        return []
    z = sides(cv.resize(image, gray.shape[::-1], interpolation=cv.INTER_AREA), a)
    found = []
    for q in z[qualify(z)]:
        x, y, r, k = q[:4]
        h = q[12]
        # The seed measures the bright patch inside the lip. Expand to
        # represent the surrounding rim. Only the lower arc follows the base.
        R = 1.18 * r
        T = np.arange(12) * np.pi / 6
        u, v = np.cos(T), np.sin(T)
        cx = x + 0.5
        cy = y + 0.5
        outline = np.column_stack(
            [
                cx + R * u,
                cy + r * np.where(v > 0, h * np.minimum(1, v * 1.18), 1.32 * k * v),
            ]
        )
        rim = np.column_stack([cx + R * u, cy + r * 1.2 * k * v])

        def norm(poly):
            return np.clip(poly / gray.shape[::-1], 0, 1)

        parts = [("bowl", norm(outline)), ("bowl_rim", norm(rim))]
        found.append(
            (
                float(q[4] + q[15]),
                parts,
                "paired curved rim and lower support with a separate wall",
                {
                    "method": "curvature and relative material contrast",
                    "rim_ratio": float(k),
                },
            )
        )
    return found
