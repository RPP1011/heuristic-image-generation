"""Groups of small foreshortened pastries with open centers."""

import cv2 as cv
import numpy as np

ANGLES = np.arange(24) * np.pi / 12
RAYS = np.stack([np.cos(ANGLES), np.sin(ANGLES) * 0.82], -1).astype("f")
SITES = RAYS * np.arange(14, dtype="f")[:, None, None] / 10


def _measure(g, rgb):
    h, w = g.shape
    warm = cv.subtract(rgb[:, :, 0], rgb[:, :, 2])
    if cv.countNonZero(cv.compare(warm, 36, cv.CMP_GT)) < 0.07 * h * w:
        return
    maybe = []
    for r in (5, 7, 9, 12, 16, 21):
        k = round(0.18 * r) * 2 + 1
        d = round(0.62 * r) * 2 + 1
        center = cv.blur(g, (k, k))
        outer = cv.blur(g, (d, d))
        v = cv.subtract(outer, center)
        good = (
            (v > 15)
            & (cv.blur(warm, (d, d)) > 42)
            & (v == cv.dilate(v, np.ones((d, d), "u1")))
        )
        y, x = np.where(good)
        if len(x) >= 2:
            take = np.argsort(v[y, x])[-45:]
            x, y = x[take], y[take]
            maybe.append(np.column_stack((x, y, np.full(len(x), r))))
    if not maybe:
        return
    a = np.vstack(maybe).astype("f")
    x, y, r = a.T
    # Cheap cross through the opening before sampling the entire annulus.
    xx = np.clip(np.rint(x[:, None] + r[:, None] * [-0.65, 0.65]).astype(int), 0, w - 1)
    yy = np.clip(np.rint(y[:, None] + r[:, None] * [-0.53, 0.53]).astype(int), 0, h - 1)
    cross = np.column_stack(
        [g[y[:, None].astype(int), xx], g[yy, x[:, None].astype(int)]]
    )
    core = g[y.astype(int), x.astype(int)].astype("f")
    keep = (cross > core[:, None] + 12).sum(1) >= 3
    a = a[keep]
    if len(a) < 2:
        return
    q = a[:, None, None, :2] + a[:, None, None, 2:] * SITES
    z = (
        cv.remap(
            rgb,
            q.reshape(len(q), -1, 2),
            None,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        .reshape(len(q), 14, 24, 3)
        .astype("f")
    )
    lum = z.mean(3)
    heat = z[:, :, :, 0] - z[:, :, :, 2]
    peak = lum[:, 4:9].max(1)
    rise = peak - lum[:, :2].mean(1)
    fall = peak - lum[:, 9:].min(1)
    warm = heat[:, 4:9].mean(1)
    core = lum[:, :2].mean((1, 2))
    active = ((rise > 10) & (fall > 8)).mean(1)
    ok = (
        ((rise > 10).mean(1) > 0.95)
        & (active > 0.65)
        & ((warm > 28).mean(1) > 0.91)
        & (warm.mean(1) > 48)
        & (rise.mean(1) > 35)
        & (fall.mean(1) > 12)
    )
    if ok.sum() < 2:
        return
    lum, heat, core, active = lum[ok], heat[ok], core[ok], active[ok]
    rim = lum[:, 5:8].mean(1)
    delta = np.maximum(rim.mean(1) - core, 1)
    crossing = np.argmax(
        lum > core[:, None, None] + delta[:, None, None] * 0.56, axis=1
    )
    width = crossing.mean(1)
    spread = crossing.std(1)
    deviation = rim.std(1) / delta
    even = ((rim - core[:, None]) > 0.65 * delta[:, None]).mean(1)
    scatter = heat[:, 5:8].std((1, 2))
    # A button on a cloth face can have a dark surround. Check whether the
    # warm band itself ends at the outer edge in most directions.
    edge = ((heat[:, 5:8].mean(1) - heat[:, 9:].min(1)) > 12).mean(1)
    return np.column_stack(
        [a[ok], width, spread, deviation, even, scatter, active, core / delta, edge]
    )


def _cluster(m):
    if m is None:
        return []
    x, y, r, width, spread, deviation, even, scatter, active, depth, edge = m.T
    seed = (
        (width > 3.45)
        & (width < 5.5)
        & (spread < 1.12)
        & (deviation < 0.23)
        & (scatter < 21)
        & (active > 0.72)
        & (even > 0.9)
        & (edge > 0.50)
    )
    near = (
        (width > 2.9)
        & (width < 6)
        & (spread < 1.75)
        & (deviation < 0.36)
        & (scatter < 28)
        & (even > 0.8)
        & (depth < 1.3)
    )
    quality = 3 * seed + active - spread * 0.24 - deviation
    keep = []
    for i in np.argsort(-quality):
        if near[i] and not any(
            np.hypot(x[i] - x[j], y[i] - y[j]) < 0.71 * (r[i] + r[j]) for j in keep
        ):
            keep.append(i)
    valid = [i for i in keep if seed[i]]
    # At least one center needs to be deep relative to its own ring,
    # allowing a peer to show more reflected light inside its opening.
    anchors = [
        i
        for i in valid
        if any(
            i != j
            and 0.7 < r[i] / r[j] < 1.43
            and np.hypot(x[i] - x[j], y[i] - y[j]) < 3.5 * (r[i] + r[j])
            and max(depth[i], depth[j]) < 0.8
            and min(depth[i], depth[j]) < 0.36
            for j in valid
        )
    ]
    return [
        (m[i], i in anchors)
        for i in keep
        if any(
            0.65 < r[i] / r[j] < 1.55
            and np.hypot(x[i] - x[j], y[i] - y[j]) < 2.5 * (r[i] + r[j])
            for j in anchors
        )
    ]


def detect(gray, image=None):
    if min(gray.shape) < 24 or image is None:
        return []
    rgb = cv.resize(image, gray.shape[::-1], interpolation=cv.INTER_AREA)
    members = _cluster(_measure(gray, rgb))
    result = []
    for row, anchor in members:
        x, y, r, width, spread, _, _, _, active, _, _ = row
        angle = np.r_[
            np.linspace(0.04, 2 * np.pi - 0.04, 7),
            np.linspace(2 * np.pi - 0.04, 0.04, 5),
        ]
        size = np.r_[np.full(7, 1.04), np.full(5, 0.1 * width)]
        q = np.column_stack((np.cos(angle), 0.82 * np.sin(angle))) * (size * r)[
            :, None
        ] + [x + 0.5, y + 0.5]
        result.append(
            (
                float(0.62 + 0.1 * anchor + 0.1 * active),
                [("donut", np.clip(q / gray.shape[::-1], 0, 1))],
                "group of foreshortened rings with similar opening widths",
                {
                    "anchor": anchor,
                    "opening_fraction": round(float(width) / 10, 3),
                    "opening_spread": round(float(spread) / 10, 3),
                    "group_size": len(members),
                },
            )
        )
    return result
