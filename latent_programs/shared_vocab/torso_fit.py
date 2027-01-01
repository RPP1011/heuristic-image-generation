"""Adjust existing narrow torsos with two continuous image-supported boundaries.

The head and leg vertices remain fixed. Every candidate displacement is in
units of the measured head. No image sample is stored in the scene.
"""

import cv2 as cv
import numpy as np

RULE = "paired flank paths below a fixed head"


def support(rgb, x, y, d, size):
    # Work in a canonical grid scaled by the measured head
    v = (np.arange(144) - 72 + 0.5) / 16
    t = (np.arange(158) - 10 + 0.5) / 16
    sx, sy = np.array(rgb.shape[1::-1]) / size
    x0, y0 = np.meshgrid((x + v * d) * sx - 0.5, (y + t * d) * sy - 0.5)
    z = cv.remap(
        rgb,
        x0.astype("f"),
        y0.astype("f"),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    )
    return z


def contrast(z):
    def evidence(g, sigma):
        g = cv.GaussianBlur(g, (0, 0), sigma)
        dx = cv.Sobel(g, cv.CV_32F, 1, 0) * 0.125
        dy = cv.Sobel(g, cv.CV_32F, 0, 1) * 0.125
        if dx.ndim == 3:
            dx, dy = [np.sqrt(np.mean(q * q, axis=2)) for q in (dx, dy)]
        mag = np.hypot(dx, dy)
        scale = mag * 0.36 + cv.GaussianBlur(mag, (0, 0), 6) + 1.2
        return cv.GaussianBlur((np.abs(dx) - 0.29 * np.abs(dy)) / scale, (5, 5), 0.98)

    return 0.55 * evidence(z, 1.05) + 0.45 * evidence(z, 2.4)


OFFSETS = np.arange(-8, 10) * 0.105


def scores(field, q):
    """Sample each possible segment on both sides of a torso."""
    # two flanks, n-1 links per flank, all displacement pairs, 10 samples per link
    n = len(q) // 2
    sides = np.array([q[:n], q[n:][::-1]])
    xy = (
        sides[:, :, None]
        + np.array([-1, 1])[:, None, None, None]
        * np.c_[OFFSETS, np.zeros_like(OFFSETS)]
    )
    a = xy[:, :-1, :, None, None]
    b = xy[:, 1:, None, :, None]
    samples = a + (b - a) * (np.arange(10)[:, None] + 0.5) / 10
    loc = (samples * 16 + [71.5, 9.5]).astype("f")
    v = cv.remap(field, loc.reshape(-1, 10, 2), None, cv.INTER_LINEAR).reshape(
        loc.shape[:-1]
    )
    return v.mean(-1), sides


def choose(s, q, prior=0.36, bend=0.30, bias=0.12):
    v, sides = s
    # Dynamic programming over successive vertices. Penalize large
    # displacements and sudden changes relative to the original side.
    penalty = prior * (OFFSETS - bias) ** 2
    jumps = bend * (OFFSETS[None, :] - OFFSETS[:, None]) ** 2
    cost = np.where(OFFSETS == 0, 0.0, -np.inf)
    cost = np.broadcast_to(cost, (2, len(OFFSETS))).copy()
    back = []
    for i in range(v.shape[1]):
        dy = sides[:, i + 1, 1] - sides[:, i, 1]
        c = (
            cost[:, :, None]
            + v[:, i] * np.clip(dy, 0.22, 1.5)[:, None, None]
            - jumps / np.maximum(0.4, dy)[:, None, None]
            - penalty
        )
        cost = c.max(1)
        back.append(c.argmax(1))
    idx = [cost.argmax(1)]
    for b in back[::-1]:
        idx.append(b[np.arange(2), idx[-1]])
    shift = OFFSETS[np.array(idx[::-1]).T]
    v = q.copy()
    v[:, 0] += np.r_[-shift[0], shift[1, ::-1]]
    return v


def fit(rows, size, shape, image, *, trace=False):
    """Return unchanged rows where a tall, narrow, headed body is absent."""
    size = np.asarray(size)
    children = {}
    for j, (part, _, _) in enumerate(rows):
        if "parent" in part:
            children.setdefault(part["parent"], []).append(j)
    result = rows
    for j, indices in children.items():
        part, body, info = rows[j]
        if part.get("role") != "person" or len(body) not in (10, 12):
            continue
        if rows[indices[0]][0].get("role") != "person_head":
            continue
        head = np.asarray(rows[indices[0]][1])
        x, y = (head.max(0) + head.min(0)) / 2
        d = np.ptp(head[:, 0])
        if d * shape[1] / size[0] < 1.68:
            continue
        q = (np.asarray(body) - [x, y]) / d
        if (
            np.ptp(q[:, 0]) > 2.15
            or np.max(np.abs(q[:, 0])) > 3.95
            or np.ptp(q[:, 1]) < 0.9
        ):
            continue
        bottom = max(np.max(np.asarray(rows[k][1])[:, 1]) for k in [j, *indices])
        if bottom - y < 4.75 * d:
            continue
        field = contrast(support(image, x, y, d, size))
        # A blank or uniformly weak field cannot justify expansion.
        if field.max() < 0.3:
            continue
        fitted = choose(scores(field, q), q)
        poly = np.clip(fitted * d + [x, y], 0, size)
        n = len(q) // 2
        if np.array_equal(fitted, q) or np.any(poly[:n, 0] >= poly[n:, 0][::-1]):
            continue
        if result is rows:
            result = rows.copy()
        if trace:
            info = {**info, "adjustment": RULE, "source_rule": info.get("rule")}
        else:
            info = info + " + " + RULE
        result[j] = (part, poly, info)
    return result
