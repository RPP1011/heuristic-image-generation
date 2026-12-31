"""Scale and move two existing groups. Only their parent transforms change."""

import math

import cv2
import numpy as np

from discovery.geometry import matrix


def area(group):
    count = sum(p["opacity"] >= 16 for p in group["parts"])
    assert count > 0 and all(p["width"] == p["height"] == 4 for p in group["parts"])
    return count * 16 * group["width"] * group["height"] / (100**2 * 256**2)


def sizes(a, b, r1, r2, sign):
    # a and b are (projected area, parent width percent, height percent).
    delta = math.log(r1 / r2) - 0.5 * math.log(a[0] / b[0])
    change = math.exp(sign * max(-math.log(2.5), min(math.log(2.5), delta)))
    factors = (2 * change / (1 + change), 2 / (1 + change))
    return tuple(
        (round(w * s), round(h * s))
        for (_, w, h), s in zip((a, b), factors, strict=True)
    )


def shape(g):
    return area(g), g["width"], g["height"]


def points(g):
    c = np.array([[p["x"], p["y"]] for p in g["parts"] if p["opacity"] >= 16])
    m = matrix(g)
    return c @ m[:2, :2].T + m[:2, 2]


def reframe(groups, radii, sign):
    before = np.concatenate([points(g) for g in groups])
    transforms = sizes(*map(shape, groups), *radii, sign)
    for g, (w, h) in zip(groups, transforms, strict=True):
        g.update(width=w, height=h)
    after = np.concatenate([points(g) for g in groups])
    # Keep the bounding center of the pair fixed, within the image edges.
    low = after.min(0)
    high = after.max(0)
    center = (before.max(0) + before.min(0) - low - high) * 0.5
    start = np.ceil(-low)
    end = np.floor(255.999 - high)
    shift = np.where(
        start <= end,
        np.clip(np.rint(center), start, end),
        np.rint(127.5 - (low + high) / 2),
    )
    for g in groups:
        g["x"] += int(shift[0])
        g["y"] += int(shift[1])


def mask(group):
    cells = np.zeros((256, 256), "uint8")
    for p in group["parts"]:
        if p["opacity"] >= 16:
            x, y = p["x"] + 126, p["y"] + 126
            cells[y : y + 4, x : x + 4] = 1
    m = matrix(group)[:2]
    m[:, 2] -= m[:, :2] @ np.float32([127.5, 127.5]) + 0.5
    return cv2.warpAffine(cells, m, (256, 256), flags=cv2.INTER_NEAREST)
