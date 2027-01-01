"""Find repeated domed pastries by radial transitions around their coatings."""

import cv2 as cv
import numpy as np

ANGLES = np.arange(24) * np.pi / 12
RAYS = np.stack([np.cos(ANGLES), np.sin(ANGLES)], -1).astype("f")
SPANS = np.arange(16, dtype="f")[:, None, None] * RAYS / 10


def measurements(gray, image):
    if image is None or min(gray.shape) < 24:
        return
    h, w = gray.shape
    rgb = cv.resize(image, (w, h), interpolation=cv.INTER_AREA)
    # Build proposals from peaks of lightness relative to saturated surroundings.
    s = cv.cvtColor(rgb, cv.COLOR_RGB2HSV)[:, :, 1]
    high = cv.addWeighted(gray, 0.65, s, -0.35, 90)
    possible = []
    for r in (5, 7, 9, 12, 15, 20, 26, 34):
        if r > 0.42 * min(h, w):
            break
        k = round(0.43 * r)
        large = round(0.96 * r)
        small = cv.blur(high, (2 * k + 1, 2 * round(0.74 * k) + 1))
        big = cv.blur(high, (2 * large + 1, 2 * round(0.74 * large) + 1))
        diff = cv.subtract(small, big)
        y, x = np.where(
            (diff > 26)
            & (diff == cv.dilate(diff, np.ones((2 * k + 1, 2 * k + 1), "u1")))
        )
        j = (x > 0.71 * r) & (x < w - 0.71 * r) & (y > 0.49 * r) & (y < h - 0.49 * r)
        if j.any():
            x, y = x[j], y[j]
            j = np.argsort(diff[y, x])[-15:]
            for k in (0.69, 0.94):
                possible.append(
                    np.column_stack(
                        [x[j], y[j], np.full(len(j), r), np.full(len(j), r * k)]
                    )
                )
    if not possible:
        return
    a = np.vstack(possible).astype("f")
    xy = a[:, None, None, :2] + a[:, None, None, 2:] * SPANS
    z = (
        cv.remap(
            rgb,
            xy.reshape(-1, 24, 2),
            None,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        .reshape(len(a), 16, 24, 3)
        .astype("f")
    )
    # The core and the surrounding edge are measured independently on 24 rays.
    luminance = z.mean(3)
    warm = z[:, :, :, 0] - z[:, :, :, 2]
    core = luminance[:, :6].mean((1, 2))
    spread = luminance[:, :6].std((1, 2))
    skin = luminance[:, 6:9].mean(1)
    interior = luminance[:, 2:6].mean(1)
    shell = luminance[:, 8:13].min(1)
    drop = interior - shell
    browning = warm[:, 6:11].max(1)
    center = warm[:, :5].mean((1, 2))
    color = browning - center[:, None]
    hue = z[:, 7:10].mean((1, 2))
    red, green, blue = hue.T
    warmth = (green - blue) / np.maximum(red - blue, 1)
    recovery = (luminance[:, 11:].max(1) - luminance[:, 7:11].min(1)).mean(1)
    active = (drop > 16) | (color > 30)
    grade = (np.clip(drop, 0, 100) + np.clip(color, 0, 80)) * 0.5
    return np.column_stack(
        [
            a,
            core,
            spread,
            center,
            drop.mean(1),
            browning.mean(1),
            active.mean(1),
            (color > 25).mean(1),
            grade.mean(1),
            luminance[:, 11:14].mean((1, 2)),
            skin.mean(1),
            warmth,
            recovery,
        ]
    )


def select(z):
    if z is None:
        return
    (
        x,
        y,
        r,
        h,
        core,
        spread,
        center,
        drop,
        edge,
        active,
        brown,
        grade,
        outside,
        skin,
        warmth,
        recovery,
    ) = z.T
    # On a coated pastry the warm edge must surround the center.
    # Luminance rises beyond this edge, excluding a uniform bright panel.
    glazed = (
        (r >= 6)
        & (edge > 80)
        & (active > 0.98)
        & (brown > 0.92)
        & (grade > 48)
        & (spread < 21)
        & (drop > 36)
        & (center > 5)
        & (outside < 115)
        & (drop < 0.72 * edge)
        & (warmth > 0.32)
        & (warmth < 0.62)
        & (recovery > 14)
    )
    # Powdered tops have little chroma. Require additional nearby peers.
    powdered = (
        (r >= 10)
        & (active > 0.95)
        & (drop > 95)
        & (spread < 18)
        & (core > 160)
        & (edge < 65)
        & (abs(center) < 35)
        & (skin > 95)
    )
    for which, mask, count in (("coated", glazed, 2), ("powdered", powdered, 4)):
        j = np.flatnonzero(mask)
        kept = []
        for i in j[np.argsort(-grade[j])]:
            if any(
                np.hypot(x[i] - x[k], y[i] - y[k]) < 0.70 * (r[i] + r[k]) for k in kept
            ):
                continue
            kept.append(i)
        groups = {}
        for i in kept:
            groups[i] = {
                k
                for k in kept
                if 0.67 < r[k] / r[i] < 1.49
                and abs(core[k] - core[i]) < 40
                and abs(edge[k] - edge[i]) < 44
                and np.hypot(
                    (x[i] - x[k]) / (r[i] + r[k]), (y[i] - y[k]) / (h[i] + h[k])
                )
                < 2.3
            }
        # Suppress chains where central discs rely on unsupported endpoints.
        # Every returned disc must retain its full neighborhood after pruning.
        support = set(kept)
        while True:
            valid = {i for i in support if len(groups[i] & support) >= count}
            if support == valid:
                break
            support = valid
        for i in kept:
            if i in support:
                yield which, z[i], len(groups[i] & support)


def detect(gray, image=None):
    if min(gray.shape) < 24 or image is None:
        return []
    if max(gray.shape) > 160:
        scale = 160 / max(gray.shape)
        size = tuple(max(1, round(v * scale)) for v in gray.shape[::-1])
        gray = cv.resize(gray, size, interpolation=cv.INTER_AREA)
    results = []
    for kind, row, count in select(measurements(gray, image)):
        x, y, r, h = row[:4]
        # The coating boundary lies inside the outer return in the sampled band.
        scale = 0.86 if kind == "coated" else 1.0
        poly = RAYS[::2] * [r, h] * scale + [x + 0.5, y + 0.5]
        outline = np.clip(poly / gray.shape[::-1], 0, 1)
        results.append(
            (
                float(row[11]),
                [("donut", outline)],
                "repeated " + kind + " pastry with distinct radial edges",
                {
                    "group_size": int(count),
                    "method": "radial luminance and color rules",
                },
            )
        )
    return results
