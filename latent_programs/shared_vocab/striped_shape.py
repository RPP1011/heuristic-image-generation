"""Locate a zebra by repeated stripes that turn over a continuous flank."""

import cv2 as cv
import numpy as np


def directions(g):
    """Gradient orientations modulo pi, weighted by local edge strength."""
    dx = cv.Sobel(g, cv.CV_32F, 1, 0) / 8
    dy = cv.Sobel(g, cv.CV_32F, 0, 1) / 8
    mag = cv.magnitude(dx, dy)

    def avg(a):
        return cv.blur(a, (7, 7))

    strength = avg(mag)
    u = avg((dx * dx - dy * dy) / (mag + 0.1))
    v = avg(2 * dx * dy / (mag + 0.1))
    scale = cv.magnitude(u, v)
    # Nearby normals must agree as axes, but cancel as signed vectors.
    region = (
        (strength > 10)
        & (scale > 0.65 * (strength + 0.1))
        & (cv.magnitude(avg(dx), avg(dy)) < 0.33 * (strength + 0.1))
    )
    return region, u / (scale + 1e-6), v / (scale + 1e-6)


def repeating(g, region, u, v):
    """Measure alternation across the stripes and persistence along them."""
    y, x = np.where(region)
    direction = np.arctan2(v[y, x], u[y, x])[:, None] / 2
    nx, ny = np.cos(direction), np.sin(direction)
    offsets = np.arange(-8, 9, dtype="f")

    def sample(t):
        xx = x[:, None] + nx * offsets - ny * t
        yy = y[:, None] + ny * offsets + nx * t
        return cv.remap(
            g,
            xx.astype("f"),
            yy.astype("f"),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        ).astype("f")

    a, b, c = sample(-3), sample(0), sample(3)
    profile = (a + 2 * b + c) / 4
    variation = abs(profile[:, 2:] - profile[:, :-2]) / 2
    swings = variation.sum(1) / (np.ptp(profile, axis=1) + 0.1)
    drift = (abs(a - b) + abs(c - b)).mean(1) / 2
    keep = (swings > 2.5) & (drift < 1.44 * variation.mean(1))
    mask = np.zeros_like(region)
    mask[y[keep], x[keep]] = True
    return mask


def lattice(u, v):
    """A single orthogonal grid can look like turning stripes at its corners.

    The normals are already represented as doubled angles. Doubling again
    maps perpendicular axes to one orientation, even on a rotated facade.
    """
    axis = np.arctan2((2 * u * v).mean(), (u * u - v * v).mean()) / 2
    aligned = abs(np.sin(axis) * u - np.cos(axis) * v) < np.sin(np.deg2rad(10))
    return aligned.mean() >= 2 / 3


def polygon(mask):
    mask = cv.dilate(
        mask.astype("u1"), cv.getStructuringElement(cv.MORPH_ELLIPSE, (9, 9))
    )
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    outer = max(contours, key=cv.contourArea)
    epsilon = 2.0
    while True:
        q = cv.approxPolyDP(outer, epsilon, True)[:, 0, :]
        if len(q) <= 12:
            return q + 0.5
        epsilon += 0.5


def legs(g, x, y, w, h):
    """Look for separated narrow supports ending below a side-on torso."""
    x0, slope = np.meshgrid(np.linspace(-0.01, 1.01, 61), np.arange(-0.56, 0.57, 0.08))
    distance = np.linspace(0, 0.56, 29)
    depth = y + min(0.38 * w, 0.78 * h)
    yy = depth + distance * w
    mid = x + w * (x0[:, :, None] + slope[:, :, None] * distance)

    def read(offset):
        return (
            cv.remap(
                g,
                (mid + w * offset).reshape(-1, len(yy)).astype("f"),
                np.broadcast_to(yy.astype("f"), (mid.size // len(yy), len(yy))),
                cv.INTER_LINEAR,
                borderMode=cv.BORDER_REPLICATE,
            )
            .reshape(mid.shape)
            .astype("f")
        )

    center = read(0)
    left, right = read(-0.065), read(0.065)
    response = np.minimum(abs(center - left), abs(center - right))
    response *= (center - left) * (center - right) > 0
    support = (response > 11) & (yy < g.shape[0] - 1)
    accum = np.cumsum(support - 0.50, axis=2)
    scores = accum.max(axis=2)
    found = []
    tips = []
    for _ in range(4):
        k, l = np.unravel_index(scores.argmax(), scores.shape)
        t = accum[k, l].argmax()
        if scores[k, l] < 4.5:
            break
        start = mid[k, l, 0]
        end = mid[k, l, t]
        # An outward extension at the very edge can be a grazing head.
        outside = (start < x + 0.12 * w and end < x) or (
            start > x + 0.88 * w and end > x + w
        )
        if (
            not outside
            and distance[t] > 0.25
            and all(abs(end - prev) > 0.065 * w for prev in tips)
        ):
            radius = 0.032 * w
            q = np.array(
                [
                    [start - radius, depth],
                    [start + radius, depth],
                    [end + 0.75 * radius, yy[t]],
                    [end - 0.75 * radius, yy[t]],
                ]
            )
            found.append(("zebra_leg", np.clip(q, 0, g.shape[1::-1])))
            tips.append(end)
        scores[abs(mid[:, :, t // 2] - mid[k, l, t // 2]) < 0.085 * w] = 0
    return found if len(tips) > 1 and np.ptp(tips) > 0.33 * w else []


def propose(gray):
    region, u, v = directions(gray)
    if region.sum() < 600:
        return
    stripes = repeating(gray, region, u, v)
    if stripes.sum() < 430:
        return
    filled = cv.morphologyEx(
        region.astype("u1"),
        cv.MORPH_CLOSE,
        cv.getStructuringElement(cv.MORPH_ELLIPSE, (11, 11)),
    )
    _, labels, stats, _ = cv.connectedComponentsWithStats(filled)
    for j, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if area < 950 or w < 48 or h < 25 or area > 0.85 * gray.size:
            continue
        body = labels == j
        patch = body & region
        strict = body & stripes
        k = int(strict.sum())
        if k < max(430, 0.29 * patch.sum()):
            continue
        dense = cv.blur(strict.astype("f"), (17, 17))
        if (dense > 0.45).sum() < 300 or dense.max() < 0.68:
            continue
        a, b = u[patch], v[patch]
        turn = 1 - np.hypot(a.mean(), b.mean())
        if turn < 0.25 or abs(b).mean() < 0.2 or (a > 0.6).mean() < 0.30:
            continue
        # Concentric decorations also curve. A common center distinguishes
        # them from bands flowing in different directions around a body.
        yy, xx = np.where(strict)
        radial = 2 * np.arctan2(yy - yy.mean(), xx - xx.mean())
        alignment = np.cos(radial) * u[strict] + np.sin(radial) * v[strict]
        if abs(alignment.mean()) > 0.7:
            continue
        if lattice(u[strict], v[strict]):
            continue
        q = polygon(body)
        x, y = q.min(0)
        w, h = np.ptp(q, axis=0)
        limbs = (
            legs(gray, x, y, w, h) if w > 1.35 * h and y + 0.67 * w < len(gray) else []
        )
        # Only accept a torso without supports when it runs off the frame.
        cropped = min(x, y, gray.shape[1] - x - w, gray.shape[0] - y - h) < 2
        if not limbs and (not cropped or k < 800 or (dense > 0.45).sum() < 0.35 * k):
            continue
        # In close groups the lower edges may already have joined the coat.
        if h > 0.66 * w:
            limbs = []
        yield float(turn), [("zebra", q), *limbs]
