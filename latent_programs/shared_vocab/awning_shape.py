"""Search for neighboring fabric arches and parasols with a visible support.

Contrast islands come from both polarities of four chromatic axes. Their
hue does not vote for an object class. A single silhouette is ambiguous
unless it has a narrow upright or a neighboring independently measured arch.
"""

from itertools import pairwise

import cv2 as cv
import numpy as np


def _blobs(rgb):
    h = len(rgb)
    chroma = cv.cvtColor(rgb, cv.COLOR_RGB2YCrCb)[:, :, 1:].astype("f") - 128
    u, v = np.moveaxis(chroma, -1, 0)
    for channel in (u, v, 0.7 * (u + v), 0.7 * (u - v)):
        for strength in (channel, -channel):
            if strength.max() < 45:
                continue
            mask = (strength > 32).astype("u1")
            if cv.countNonZero(mask) < 60:
                continue
            mask = cv.medianBlur(mask, 3)
            contours, _ = cv.findContours(
                mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
            )
            for contour in contours:
                x, y, w, depth = cv.boundingRect(contour)
                if (
                    w < 30
                    or not 4 <= depth <= 1.25 * w
                    or not 0.03 * h <= y <= 0.72 * h
                ):
                    continue
                blob = np.zeros((depth, w), "u1")
                cv.drawContours(blob, [contour], 0, 1, -1, offset=(-x, -y))
                yield x, y, blob


def _intervals(top):
    """Split a shared contour at valleys between crests."""
    width = len(top)
    yield 0, width
    if width < 60:
        return
    v = cv.GaussianBlur(top[None, :], (7, 1), 1.45)
    peaks = np.flatnonzero(v == cv.dilate(v, np.ones((1, 11), "u1")))
    cuts = [0]
    for j in peaks:
        if (
            9 <= j <= width - 9
            and v[0, j] - max(v[0, j - 9 : j].min(), v[0, j + 1 : j + 10].min()) >= 1
        ):
            cuts.append(j)
    if len(cuts) > 1:
        cuts.append(width)
        for a, b in pairwise(cuts):
            if b - a >= 30:
                yield a, b


def _supports(gray, rgb, poly):
    x = poly[:9, 0].astype(int)
    top = poly[:9, 1]
    base = poly[9:, 1][::-1]
    span = x[-1] - x[0] + 1
    y = np.median(base)
    height = y - np.min(top)

    def sample(row):
        return rgb[np.rint(row).astype(int).clip(0, len(gray) - 1), x].astype("f")

    mid = sample(0.55 * top + 0.45 * base)
    below = sample(base + 0.16 * height)
    above = sample(top - 0.22 * height)
    center = np.median(mid, axis=0)
    delta = mid - center
    # Demand consistent material inside the shape. Allow shadows.
    scatter = abs(delta - delta.mean(1)[:, None]).mean()
    outer = np.minimum(
        np.linalg.norm(below - center, axis=1), np.linalg.norm(above - center, axis=1)
    )
    contrast = np.clip((outer - np.linalg.norm(delta, axis=1)) / 100, 0, 1).mean()
    # The stem may be a bright or dark ridge against its surroundings.
    bottom = round(y + 0.42 * span)
    post = 0.0
    if min(len(gray), bottom) > round(y) + 4:
        line = gray[round(y) : bottom, x[4] - 5 : x[4] + 6].astype("f")
        left, axis, right = line[:, :-4], line[:, 2:-2], line[:, 4:]
        for direction in (1, -1):
            ridge = np.minimum(direction * (axis - left), direction * (axis - right))
            post = max(post, np.clip(ridge / 24, -1, 1).mean(0).max())
    return scatter, contrast, post


def _arcs(gray, rgb, x, y, blob):
    height, width = blob.shape
    top = blob.argmax(0).astype("f")
    bottom = height - blob[::-1].argmax(0)
    for start, end in _intervals(top):
        w = end - start
        a, c = top[start:end], bottom[start:end]
        k = w // 12
        mid = a[4 * k : -4 * k].mean()
        left, right = a[:k].mean() - mid, a[-k:].mean() - mid
        rise = (left + right) * 0.5
        depth = np.median(c) - mid
        if (
            not 0.076 * w <= rise <= 0.5 * w
            or min(left, right) < 0.24 * rise
            or not 0.12 * w < depth < 0.75 * w
        ):
            continue
        # Account for tilt with a linear term. Sample the actual silhouette
        # for the output even where the smooth reference arc disagrees.
        u = np.linspace(-1, 1, w)
        roof = (
            rise * (1 - np.sqrt(1 - 0.85 * u * u)) / 0.45
            + 0.52 * (right - left) * u
            + mid
        )

        # Straight roof slopes can fit the envelope. Compare the same
        # observations to a gable with its own height, tilt and rise.
        def residual(basis, u=u, a=a):
            design = np.stack((np.ones_like(u), u, basis), axis=1)
            model = np.linalg.lstsq(design, a, rcond=None)[0]
            return np.mean(abs(design @ model - a))

        if residual(abs(u)) + 0.125 < residual(1 - np.sqrt(1 - 0.85 * u * u)):
            continue
        error = abs(roof - a).mean() / rise
        lip = abs(c - np.median(c)).mean() / depth
        ridge = abs(np.diff(a))
        rough = ridge.mean()
        quality = 1 - error - 0.45 * lip - 0.04 * rough
        if error >= 0.18 or quality <= 0.7 or ridge.max() > 2 or rough > 0.85:
            continue
        j = np.linspace(0, w - 1, 9).round().astype(int)
        low = np.clip(np.minimum(c[j], mid + 1.09 * depth), a[j] + 1, height)
        q = np.c_[x + start + np.r_[j, j[::-1]], y + np.r_[a[j], low[::-1]]]
        scatter, contrast, post = _supports(gray, rgb, q)
        if scatter > 12:
            continue
        if post > 0.5 and error < 0.14:
            yield start, end, quality, q, True
        elif w < width and contrast > 0.65 and rough < 0.6:
            yield start, end, quality, q, False


def detect(gray, image=None):
    """Return normalized canopy outlines. A support is evidence only."""
    if image is None or min(gray.shape) < 16 or gray.shape[1] < 30:
        return []
    size = np.array(gray.shape[::-1])
    rgb = cv.resize(image, tuple(size), interpolation=cv.INTER_AREA)
    candidates = []
    for x, y, blob in _blobs(rgb):
        arcs = list(_arcs(gray, rgb, x, y, blob))
        for a, b, score, q, post in arcs:
            # A flat one-pixel crease can create two successive extrema.
            if post or any(
                abs(end - a) <= 1 or abs(start - b) <= 1 for start, end, *_ in arcs
            ):
                candidates.append((float(score), q, post))
    result = []
    seen = []
    for score, q, post in sorted(candidates, key=lambda c: -c[0]):
        center = q.mean(0)
        if any(np.linalg.norm(p - center) < 0.3 * np.ptp(q[:, 0]) for p in seen):
            continue
        seen.append(center)
        rule = (
            "arched canopy with central support"
            if post
            else "adjacent fabric arches with separate crests"
        )
        # Keep nine measurements on the curved roof. The nearly level
        # hem needs only its ends and midpoint in the 12-vertex latent.
        outline = np.vstack([q[:9], q[9::4]])
        result.append(
            (
                score,
                [("umbrella", outline / size)],
                rule,
                {"method": "chromatic boundaries and curvature"},
            )
        )
    return result
