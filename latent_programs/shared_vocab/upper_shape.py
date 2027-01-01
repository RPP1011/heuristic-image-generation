"""Search for upper-body outlines with independent left and right shoulder fits.

All coordinates are in the input luminance plane. The score measures edge
agreement, not confidence. Neither clothing hues nor named objects enter.
"""

from functools import lru_cache
from itertools import product

import cv2 as cv
import numpy as np

from .figures import chain, stance


def _field(gray):
    """Normal orientation with and without contrast polarity, normalized locally."""
    g = cv.GaussianBlur(gray.astype("f"), (3, 3), 0.7)
    u = cv.Sobel(g, cv.CV_32F, 1, 0) / 8
    v = cv.Sobel(g, cv.CV_32F, 0, 1) / 8
    strength = np.hypot(u, v)
    weight = np.minimum(1, strength / (cv.blur(strength, (9, 9)) + 1.7))
    u = u / (0.1 + strength)
    v = v / (0.1 + strength)
    data = np.dstack(
        [u * weight, v * weight, (u * u - v * v) * weight, 2 * u * v * weight, weight]
    )
    return cv.GaussianBlur(data, (3, 3), 0.58)


@lru_cache(1)
def _templates():
    """Measure in head diameters, eight samples wide at each pyramid level."""
    theta = np.linspace(-2.28, 2.28, 15)
    u, v = np.sin(theta), -np.cos(theta)
    crown = np.stack([4 * u, 4.6 * v, u, v], 1)
    # Bilinear splatting lets the same arcs be tested at every pixel by convolution.
    kernels = np.zeros((5, 11, 11), "f")
    coeff = np.array([u, v, u * u - v * v, 2 * u * v, np.ones_like(u)])
    x, y = crown[:, 0] + 5, crown[:, 1] + 5
    for i, j in product(range(2), repeat=2):
        a, b = x.astype(int) + i, y.astype(int) + j
        weight = (1 - abs(a - x)) * (1 - abs(b - y)) / len(x)
        for k, c in zip(kernels, coeff, strict=True):
            np.add.at(k, (b, a), c * weight)

    paths = []
    lines = []
    drift = []
    for sign, start, width, lean in product(
        [-1, 1], [3.2, 4.6], [5.7, 7.8, 10.4], [-2, 0, 2]
    ):
        path = [
            (2.2, start),
            (width - 0.95, start + 2),
            (width, start + 4),
            (width + lean, 15.0),
            (0.83 * width + lean * 1.4, 21.0),
        ]
        paths.append(np.array(path) * [sign, 1])
        lines.append(chain(path, [5, 3, 5, 5]) * [sign, 1, sign, 1])
        drift.append(lean)
    return kernels, crown, np.array(paths), np.array(lines), np.array(drift)


def _measure(field, xy, parts):
    points = parts[None, ..., :2] + xy.reshape((-1,) + (1,) * (parts.ndim - 1) + (2,))
    data = cv.remap(
        field, points.reshape(len(xy), -1, 2).astype("f"), None, cv.INTER_LINEAR
    )
    u, v = np.moveaxis(parts[..., 2:], -1, 0)
    i, j, a, b, m = np.moveaxis(data.reshape((len(xy), *parts.shape[:-1], 5)), -1, 0)
    return i * u + j * v, a * (u * u - v * v) + 2 * b * u * v, m


def _scan(gray, diameter):
    scale = 8 / diameter
    g = cv.resize(gray, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    field = _field(g)
    kernels, crown, _, lines, drift = _templates()
    sa, sb, aa, ab, mag = [
        cv.filter2D(f, -1, k) for f, k in zip(cv.split(field), kernels, strict=True)
    ]
    head = 0.36 * abs(sa + sb) + 0.53 * (aa + ab) + 0.11 * mag
    head[:4] = -1
    head[-14:] = -1
    head[:, :5] = -1
    head[:, -5:] = -1
    y, x = np.where((head >= cv.dilate(head, np.ones((5, 5), "u1"))) & (head > 0.4))
    if not len(x):
        return
    idx = np.argsort(-head[y, x])[:12]
    x, y = x[idx], y[idx]
    xy = np.stack([x, y], 1)
    _, arc, _ = _measure(field, xy, crown)
    neck = arc[:, [0, 1, -2, -1]].mean(1)
    crest = arc[:, 5:10].mean(1)

    signed, power, magnitude = _measure(field, xy, lines)
    signed *= np.sign(signed.mean(-1, keepdims=True))
    agreement = 0.31 * signed + 0.59 * power + 0.1 * magnitude
    side = (agreement[:, :, :8].mean(-1) + agreement[:, :, 8:].mean(-1)) / 2
    half = side.shape[1] // 2
    left = side[:, :half].argmax(1)
    right = side[:, half:].argmax(1) + half
    j = np.arange(len(x))
    a, b = side[j, left], side[j, right]
    fit = (
        0.55 * head[y, x]
        + 0.08 * neck
        + 0.03 * crest
        + 0.19 * (a + b)
        + 0.24 * np.minimum(a, b)
        - 0.006 * abs(drift[left] + drift[right])
    )
    yield from zip(
        fit, x / scale, y / scale, np.full(len(x), diameter), left, right, strict=True
    )


def _verify(gray, candidates):
    """Test the neck opening and check for vertical rails and smooth lookalikes."""
    fit, x, y, d = np.array(candidates).T[:4]
    g = gray.astype("f")

    def sample(dx, dy):
        return cv.remap(
            g,
            (x[:, None] + d[:, None] * dx).astype("f"),
            (y[:, None] + d[:, None] * dy).astype("f"),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )

    theta = np.linspace(-np.pi, np.pi, 40, endpoint=False)

    def radial(r):
        return sample(r * np.sin(theta), -r * 1.15 * np.cos(theta))

    change = radial(0.77) - radial(0.33)
    fringe = change[:, 6:35]
    base = np.hstack([change[:, :6], change[:, 35:]])
    pol = fringe.mean(1)
    smooth = fringe.std(1) / (abs(pol) + 0.5)
    gap = base.mean(1) / np.where(abs(pol) > 0.1, pol, 1)
    xx, yy = np.meshgrid(np.arange(-12, 13), np.arange(-10, 27))
    patch = sample(xx.ravel() / 10, yy.ravel() / 10).reshape(len(x), 37, 25)
    dy, dx = np.gradient(patch, axis=(1, 2))

    def balance(region):
        return np.mean(abs(dy[:, region]), (1, 2)) / (
            1 + np.mean(abs(dx[:, region]), (1, 2))
        )

    head = balance(slice(4, 17))
    shoulders = balance(slice(12, 30))
    face = patch[:, 7:15, 9:16].std((1, 2))
    chest = patch[:, 16:26, 10:15].std((1, 2))
    usable = (head > 0.45) & (shoulders > 0.45) & (face > 8) & (len(g) - y > 2.1 * d)
    score = (
        fit
        + 0.03 * np.log2(d / 8)
        + 0.1 * (np.minimum(1, head) + np.minimum(1, shoulders) - 1)
        + 0.05 * (np.minimum(1, face / 20) + np.minimum(1, chest / 20) - 1)
        + 0.05 * (0.7 - np.minimum(1.5, smooth))
        + 0.07 * np.clip(0.6 - gap, -1, 1)
    )
    return np.where(usable, score, 0)


def propose(gray160):
    """Yield a root torso and its head, with legs only where the stance is supported."""
    gray = gray160
    candidates = []
    for diameter in (13.25, 15.25, 17.5, 20, 23, 26.5, 30.5, 35, 40, 46, 53):
        if diameter * 2 > len(gray):
            break
        candidates.extend(_scan(gray, diameter))
    if not candidates:
        return
    candidates = sorted(candidates, reverse=True)[:10]
    scores = _verify(gray, candidates)
    paths = _templates()[2]
    keep = []
    for j in np.argsort(-scores):
        _, x, y, d, left, right = candidates[j]
        if scores[j] < 0.965 or (d < 15 and scores[j] < 1.0):
            continue
        if any(np.hypot(x - a, y - b) < max(d, c) for a, b, c in keep):
            continue
        keep.append((x, y, d))
        body = np.vstack([paths[left], paths[right][::-1]]) * d / 8 + [x, y]
        theta = np.arange(10) * np.pi / 5
        head = np.column_stack((0.5 * np.sin(theta), -0.58 * np.cos(theta))) * d + [
            x,
            y,
        ]
        parts = [("person", body), ("person_head", head)]
        if len(gray) - y < 4.5 * d:
            body[[4, 5], 1] = min(len(gray), y + 3.8 * d)
        else:
            support, legs, _ = stance(gray, x, y, d)
            if support > 0.13:
                parts.extend(("leg", leg) for leg in legs)
            else:
                body[[4, 5], 1] = y + 3.25 * d
        yield (
            float(scores[j]),
            [(role, np.clip(poly, 0, gray.shape[1::-1])) for role, poly in parts],
        )
