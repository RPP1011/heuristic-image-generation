"""Find broad open sky ending in a continuous foreground skyline.

The top-down search follows the visible silhouette. A gradient in an empty
field alone is insufficient. The silhouette must lead into sustained detail
over most of its width. Small sky patches between branches are out of scope.
"""

import cv2 as cv
import numpy as np


def skyline(strength):
    """First structured edge per column, suppressing narrow poles and wires."""
    height = strength.shape[0]
    local = cv.blur(strength, (3, 3))
    noise = np.median(local[: max(3, height // 17)])
    if noise > 5:
        return None
    strong = local > max(4, 2.5 * noise)
    first = strong.argmax(axis=0)
    first[~strong.any(axis=0)] = height - 1
    depth = cv.medianBlur(first[None].astype("u1"), 7)[0].astype(int)
    # Silhouettes should terminate open space over almost the entire width.
    # Frames around photographs often leave a smooth path down both sides.
    if (
        (depth > 3).mean() < 0.87
        or depth.max() > 0.9 * height
        or not 0.07 * height < depth.mean() < 0.72 * height
    ):
        return None
    return depth


def polygon(depth):
    """Keep a monotone skyline with room for the two upper corners."""
    w = len(depth)
    line = np.column_stack([np.arange(w), depth.clip(1)]).astype("f")
    tol = 0.75
    while True:
        simplified = cv.approxPolyDP(line, tol, False)[:, 0]
        if len(simplified) <= 10:
            break
        tol *= 1.25
    return np.vstack([[0, 0], [w - 1, 0], simplified[::-1]]).astype("f")


def propose(gray):
    """Yield at most one sky area in the native 160-long-side frame."""
    h, w = gray.shape
    if min(h, w) < 40:
        return
    g = cv.GaussianBlur(gray.astype("f"), (3, 3), 0.65)
    dx = cv.Sobel(g, -1, 1, 0) / 8
    dy = cv.Sobel(g, -1, 0, 1) / 8
    strength = cv.magnitude(dx, dy)
    depth = skyline(strength)
    if depth is None:
        return
    y = np.arange(h)[:, None]
    x = np.arange(w)
    open_space = y < depth
    textured = strength > 7
    if textured[open_space].mean() > 0.10:
        return
    # Haze or a diffuse cloud layer can vary with elevation. Abrupt changes
    # across the same row are evidence for several separate surfaces.
    lengths = open_space.sum(1)
    row = (g * open_space).sum(1) / lengths.clip(1)
    residual = (g - row[:, None])[open_space]
    agreement = (abs(residual) < 12).mean()
    rms = np.sqrt(np.mean(residual**2))
    if agreement < 0.82 or rms > 15:
        return
    visible = row[lengths > 0.35 * w]
    if len(visible) < 5:
        return
    change = visible[-3:].mean() - visible[:3].mean()
    # Prefer illumination rising toward the horizon, as in a hazy scene.
    # In its absence a long, level skyline can supply geometric support.
    # A vertical wall behind a single object is otherwise easily confused.
    horizon = np.bincount(depth, minlength=h)
    level_support = np.max(np.convolve(horizon, np.ones(5), "valid")) / w
    level = level_support > 0.55 and depth.mean() > 0.12 * h and rms < 6
    if change < 3.5 and (not level or change < -8):
        return
    if g[open_space].std() < 2:
        return
    # Require independent evidence on the foreground side. Flat edges on
    # ceilings and smooth walls lack sustained structured texture below.
    detail = cv.blur(textured.astype("f"), (7, 13))
    dense = (detail[(depth + 10).clip(0, h - 1), x] > 0.24).mean()
    if dense < 0.65:
        return
    offset = np.arange(7)[:, None]
    iy = (depth + offset).clip(0, h - 1)
    edge = -dy[iy, x]
    support = (edge.max(0) > 8).mean()
    if support < 0.51:
        return
    below = (y >= depth) & (y < depth + 24)
    contrast = g[open_space].mean() - g[below].mean()
    if contrast < 10 and (rms > 8 or dense < 0.75 or support < 0.60 or contrast < -10):
        return
    # Step up to the edge, respecting foreground objects protruding above
    # the horizon. A short median smooth avoids jumping to isolated features.
    snap = depth + np.argmax(abs(dy[iy, x]) / (1 + 0.18 * offset), axis=0)
    snap = cv.medianBlur(snap[None].astype("u1"), 3)[0]
    jumps = (abs(np.diff(depth)) > 7).mean()
    score = (
        0.2 * agreement
        + 0.2 * dense
        + 0.2 * support
        + 0.15 * min(1, max(0.5, contrast / 45))
        + 0.1 * (depth > 3).mean()
        + 0.15 * max(0, 1 - rms / 20)
        - jumps
    )
    # Strong geometric horizons can remain persuasive even when viewed
    # against light foregrounds, which depress signed contrast scores.
    if score < (0.77 if level else 0.86):
        return
    yield float(score), [("sky", polygon(snap))]


def search(gray):
    """Keep the stricter geometric fit when available, then try the band votes."""
    from .sky_cells import estimate

    first = next(propose(gray), None)
    if first is not None:
        yield first
        return
    result = estimate(gray)
    if result is None:
        return
    rule, depth = result
    dy = cv.Sobel(gray, cv.CV_32F, 0, 1) / 8
    y = (depth[None] + np.arange(-1, 2)[:, None]).clip(0, len(gray) - 1)
    supported = abs(dy[y, np.arange(len(depth))]).max(0) > 4
    yield float(supported.mean()), [("sky", polygon(depth))], {"sky_rule": rule}
