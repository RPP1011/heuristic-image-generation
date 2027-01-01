"""Find stable umbrella canopies in an unpadded, 160-pixel RGB frame.

Contrast sweeps supply closed boundaries. A fitted underside separates
the cap from hanging structures. Only an estimated canopy is emitted.
"""

import cv2 as cv
import numpy as np

RULE = "persistent canopy outline above a sloping rim"


def axes(rgb):
    # A common additive shift does not affect differences, every axis competes on equal terms.
    q = rgb.astype("f")
    yield rgb.mean(2).astype("u1")
    for j in range(3):
        delta = q[:, :, j] - 0.5 * (q[:, :, (j + 1) % 3] + q[:, :, (j + 2) % 3])
        yield np.clip(128 + delta, 0, 255).astype("u1")


def profiles(rgb):
    """Fit vertical profiles against an arch and a pointed crown."""
    h, w = rgb.shape[:2]
    samples = []
    for im in axes(rgb):
        im = cv.GaussianBlur(im, (3, 3), 0.55)
        for cut in range(10, 251, 12):
            for q in cv.findContours(
                cv.compare(im, cut, cv.CMP_GT), cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE
            )[0]:
                if len(q) < 6:
                    continue
                x, y, d, b = cv.boundingRect(q)
                if not (
                    d >= 19
                    and b >= 4
                    and 0.105 * d <= b < 0.75 * d
                    and x > 0
                    and y > 0
                    and x + d < w
                    and y + b < h
                ):
                    continue
                area = cv.contourArea(q)
                if not 0.24 * b * d <= area <= 0.88 * b * d:
                    continue
                hull = cv.convexHull(q)
                solid = area / cv.contourArea(hull)
                if solid < 0.62:
                    continue
                layer = np.zeros((b, d), "u1")
                cv.fillPoly(layer, [q], 1, offset=(-x, -y))
                sel = (np.arange(0.5, 20) * d / 20).astype(int)
                z = layer[:, sel]
                upper = y + z.argmax(0)
                lower = y + b - z[::-1].argmax(0)
                samples.append((x + 0.5 * d, d, upper, lower, z.sum(0)))
    if not samples:
        return np.empty((0, 6), "f")
    x, d, upper, lower, count = [np.array(v) for v in zip(*samples)]
    u = np.arange(0.5, 20) / 20 - 0.5
    # boundary of the underside, tolerate a protruding support
    slope = np.median((lower[:, 11:19] - lower[:, 1:9]), 1) * 2 / d
    base = np.median(lower[:, 1:-1] - u[None, 1:-1] * slope[:, None] * d[:, None], 1)
    height = base[:, None] + slope[:, None] * d[:, None] * u - upper
    rise = np.percentile(height[:, 5:-5], 75, axis=1).clip(2)
    tilt = slope[:, None]
    depth = rise[:, None]
    y = base[:, None] + tilt * d[:, None] * u
    lip = abs(lower - y) / depth
    err = abs(height / depth - 1 + 0.82 * (2 * u) ** 2)
    crown = abs(height / depth - 1 + 0.85 * abs(2 * u))
    residual = np.minimum(err.mean(1), crown.mean(1))
    side = ((height[:, 1:5] + height[:, 15:19][:, ::-1]) * 0.5).mean(1) / rise
    tips = np.maximum(height[:, 0:2].mean(1), height[:, -2:].mean(1)) / rise
    flat = np.minimum(height[:, :4].mean(1), height[:, -4:].mean(1)) / rise
    cover = np.mean((abs(lower - upper - count) < 1.1), 1)
    asymmetry = abs(height[:, :10] - height[:, ::-1][:, :10]).mean(1) / rise
    score = (
        1.2
        - residual
        - 1.05 * np.minimum(lip, 0.32).mean(1)
        - 0.25 * asymmetry
        - 0.12 * abs(tips - 0.36)
        - 0.3 * (1 - cover)
    )
    ok = (
        (rise / d >= 0.12)
        & (rise / d < 0.52)
        & (abs(slope) < 0.35)
        & (side < 0.86)
        & (flat > 0)
        & (tips < 0.88)
    )
    shape = np.column_stack([score, x, base, d, rise / d, slope])
    idx = np.where(ok)[0]
    return shape[idx].astype("f")


def selected(q, score):
    used = []
    for j in np.argsort(-score):
        _s, x, y, d, _b, _t = q[j]
        if any(
            abs(x - q[k, 1]) < 0.27 * d
            and abs(y - q[k, 2]) < 0.17 * d
            and min(d, q[k, 3]) > 0.58 * max(d, q[k, 3])
            for k in used
        ):
            continue
        used.append(j)
        if len(used) >= 20:
            break
    return np.array(used, int)


def polygon(row):
    _s, x, y, w, r, t = row
    u = np.linspace(-0.5, 0.5, 9)
    v = -r * (1 - 0.82 * (2 * u) ** 2)
    top = np.column_stack((u, v + t * u))
    u = np.array([0.48, 0.0, -0.48])
    return np.vstack((top, np.column_stack((u, t * u)))) * w + [x, y]


def sample(rgb, x, y, w, tilt, u, v):
    d = w / np.hypot(1, tilt)
    mx = (x - 0.5 + d * (u - tilt * v)).astype("f")
    my = (y - 0.5 + d * (v + tilt * u)).astype("f")
    return cv.remap(
        rgb, mx, my, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
    ).astype("f")


def evidence(rgb, b):
    """Compare edge contrast to texture on both sides across thirds."""
    _s, x, y, w, d, t = b.T[:, :, None]
    u = np.linspace(-0.46, 0.46, 21, dtype="f")[None, :]
    v = -d * (1 - 0.16 * abs(2 * u) - 0.84 * (2 * u) ** 2)
    band = np.maximum(0.029, np.minimum(1.23 / w, d * 0.22))

    def q(v):
        return sample(rgb, x, y, w, t, u, v)

    def dist(a, b):
        return np.sqrt(np.mean((a - b) ** 2, axis=-1))

    cap = q(v + band)
    mid = q(v * 0.5)
    lip = q(-0.86 * band)
    high = q(v - band)
    low = q(band)
    outer = q(v - 2.3 * band)
    under = q(2.3 * band)
    a = dist(high, cap)
    b = dist(low, lip)
    texture = dist(cap, mid) + dist(lip, mid)

    def ratio(left, right):
        return (left - right) / (left + right + 16)

    edge = 0.65 * ratio(a, dist(outer, high)) + 0.35 * ratio(b, dist(under, low))
    top = ratio(dist(outer, mid), texture / 2)
    bottom = ratio(dist(under, mid), texture / 2)
    overall = ratio((a + b) * 0.5, texture * 0.5)
    regions = (0.43 * edge + 0.22 * overall + 0.21 * top + 0.14 * bottom).reshape(
        len(edge), 3, 7
    )
    st = regions.mean(2)
    res = 0.7 * st.mean(1) + 0.30 * st.min(1)
    return res


def isolation(rgb, row):
    """Extra evidence when both contours are isolated from nearby edges."""
    _, x, y, d, h, t = row[None].T[:, :, None]
    u = np.linspace(-0.44, 0.44, 31)[None, :]

    def pixat(v):
        return sample(rgb, x, y, d, t, u, v)[0]

    def change(a, b):
        return np.sqrt(((a - b) ** 2).mean(-1))

    v = -h * (1 - 0.82 * (2 * u) ** 2)
    k = np.maximum(0.025, 1.18 / d)
    outside = pixat(v - k)
    below = pixat(k)
    rim = change(pixat(v + k), outside) + change(pixat(-k), below)
    border = change(pixat(v - 2 * k), outside) + change(below, pixat(2 * k))
    return float(rim.mean() / (border.mean() + 8))


def detect(rgb):
    """Return normalized geometry. Scores rank shape fits, not probabilities."""
    q = profiles(rgb)
    if not len(q):
        return []
    # Bound memory on textures with many repeated arches.
    if len(q) > 512:
        q = q[np.argsort(-q[:, 0], kind="stable")[:512]]
    s, x, y, w, h, _t = q.T
    # Repeated outlines in separate slices through the image.
    X = (x - x[:, None]) / w[:, None]
    Y = ((y - h * w * 0.5) - (y - h * w * 0.5)[:, None]) / (w * h)[:, None]
    W = w / w[:, None] - 1
    H = h / h[:, None] - 1
    overlap = np.exp(
        -((X / 0.10) ** 2) - (Y / 0.19) ** 2 - (W / 0.20) ** 2 - (H / 0.35) ** 2
    )
    reliability = (overlap * np.clip((s - 0.65) * 2.8, 0.1, 1)).sum(1)
    test = s + 0.07 * np.log(reliability + 0.1)

    k = selected(q, test)
    found = []
    for j, edge in zip(k, evidence(rgb, q[k]), strict=True):
        row = q[j]
        geom, _, base, width, rise, _ = row
        score = float(test[j] + 0.10 * edge)
        repeat = float(reliability[j])
        # Require space to see both the apex and the area below the rim.
        if not (
            0.18 * len(rgb) <= base <= 0.64 * len(rgb)
            and base + 0.5 * width <= len(rgb)
            and base - rise * width >= 0.12 * width
            and width >= 24
            and 0.16 <= rise <= 0.45
        ):
            continue
        if geom < 0.95 or repeat < 3 or score < 1.15:
            continue
        isolated = isolation(rgb, row)
        if not ((score >= 1.19 and repeat >= 4) or isolated >= 5):
            continue
        poly = np.clip(polygon(row) / rgb.shape[1::-1], 0, 1)
        found.append(
            (
                score,
                poly,
                {
                    "profile": round(float(geom), 4),
                    "persistence": round(repeat, 4),
                    "isolation": round(isolated, 4),
                },
            )
        )
    return found
