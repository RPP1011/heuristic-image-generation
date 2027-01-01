"""Search for textured meal bowls, including circular and dark-rimmed openings.

Each contour supplies its own shape. Opposite transitions along a ray suggest
a rim, while a single transition in clutter is a weaker cue. This does not
identify what is in the bowl or establish that a circular dish has depth.
"""

import cv2 as cv
import numpy as np

from .table_shape import _seeds

RULE = "projected rim with texture in the opening"


def _measure(gray, seeds):
    x, y, r, k, t, _ = np.asarray(seeds).T
    # Resolve the two axes from the ellipse. Sampling equally spaced angles
    # avoids giving one large patch of texture all the weight.
    a = np.arange(72) * np.pi / 36
    dx = r[:, None] * np.cos(a)
    dy = k[:, None] * r[:, None] * np.sin(a) + t[:, None] * dx
    axes = np.stack((dx, dy), axis=-1)
    center = np.column_stack((x, y))
    points = (
        center[:, None, None, :]
        + axes[:, None] * np.arange(3, 57)[None, :, None, None] / 40
    )
    values = (
        cv.remap(
            gray,
            points.reshape(len(seeds), -1, 2).astype("f"),
            None,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        .reshape(points.shape[:-1])
        .astype("f")
    )

    # A rim must have a consistent edge around the whole opening.
    grad = values[:, 35:42] - values[:, 31:38]
    response = (grad / 42).clip(-1, 1).mean(2)
    edge = abs(response).max(1)
    sign = np.sign(response[np.arange(len(seeds)), abs(response).argmax(1)])[
        :, None, None
    ]
    support = (grad * sign).max(1) > 18
    weakest = support.reshape(len(seeds), 6, 12).mean(2).min(1)

    # Text, hands on a clock and spokes often leave quiet intervals in the
    # middle. Look for variation across rings as well as along each ray.
    core = values[:, 4:26]
    radial = (abs(np.diff(core, axis=1)) / 18).clip(0, 1)
    radial_min = radial.reshape(len(seeds), 21, 8, 9).mean((1, 3)).min(1)
    change = abs(np.diff(core, axis=2))
    angular = (change / 18).clip(0, 1).mean((1, 2))
    filled = (
        (edge > 0.77)
        & (weakest > 0.73)
        & (radial.mean((1, 2)) > 0.27)
        & (angular > 0.36)
    )

    band = values[:, 31:40] * sign
    rim = band.min(1)
    inside = core.mean(1) * sign[:, 0]
    outside = values[:, 43:51].mean(1) * sign[:, 0]
    lip = ((np.minimum(inside, outside) - rim) / 40).clip(-1, 1).mean(1)
    width = (band - rim[:, None] < 20).sum(1).mean(1)
    rough = (abs(np.diff(values[:, 31:37], axis=2)) / 18).clip(0, 1).mean(2).min(1)
    isolated = (
        (lip > 0.58)
        & (rough < angular * 0.95)
        & (width > 1.8)
        & (radial_min > 0.25)
        & (k > 0.60)
        & (edge > 0.88)
        & (change.mean((1, 2)) > 0.8 * change.std((1, 2)))
        & (np.median(change, axis=(1, 2)) > 5)
    )

    # A lip can be almost hidden by the contents. In this mode the dark
    # opening must meet a lighter surround, with structure on either side.
    outer = (abs(np.diff(values[:, 43:], axis=2)) / 18).clip(0, 1).mean((1, 2))
    inner = (abs(np.diff(values[:, 23:31], axis=2)) / 18).clip(0, 1).mean((1, 2))
    returns = ((values[:, 42:] - values[:, 40:52]) * sign).min(1)
    cluttered = (
        (sign[:, 0, 0] > 0)
        & (outer > 0.57)
        & (inner > 0.48)
        & (weakest > 0.80)
        & ((returns < -38).mean(1) > 0.16)
    )

    score = angular + edge + weakest + 0.25 * lip
    for i in np.flatnonzero(filled & (isolated | cluttered)):
        yield float(score[i]), seeds[i], width[i], bool(isolated[i])


def _varied(gray, seed):
    """Reject parallel stripes even when polar samples vary in both directions."""
    x, y, r, k, t, _ = seed
    yy, xx = np.indices(gray.shape)
    uv = np.hypot(xx - x, (yy - y - (xx - x) * t) / k)
    inside = uv < 0.68 * r
    dx = cv.Sobel(gray, cv.CV_32F, 1, 0)[inside]
    dy = cv.Sobel(gray, cv.CV_32F, 0, 1)[inside]
    a, b, c = dx @ dx, dx @ dy, dy @ dy
    return np.hypot(a - c, 2 * b) < 0.78 * (a + c)


def _parts(gray, seed, width, seeds):
    from .dish_shape import _parts as bowl_parts

    x, y, r, k, t, error = seed
    parts = bowl_parts(gray, (x, y, r, t, min(k, 1), error), width * 45 / 40)
    # A visible filling can itself trace a smaller ellipse. If a concentric
    # wall encloses it, preserve that inner boundary and choose the outer
    # contour as the opening. Require support beyond both axes.
    for candidate in sorted(seeds, key=lambda row: -row[2]):
        u, v, radius, ratio, tilt, err = candidate
        if not 1.15 * r < radius < 1.5 * r or np.hypot(x - u, y - v) > 0.25 * r:
            continue
        dx, dy = (parts[1][1] - [u + 0.5, v + 0.5]).T
        if np.hypot(dx, (dy - dx * tilt) / ratio).max() > 0.92 * radius:
            continue
        shell = bowl_parts(
            gray, (u, v, radius, tilt, min(ratio, 1), err), width * 45 / 40
        )
        parts = [*shell[:2], ("bowl_interior", parts[1][1])]
        break
    return [(name, q / gray.shape[::-1]) for name, q, *_ in parts]


def detect(gray, image=None):
    """Return normalized outlines for independent insertion in the scene."""
    if min(gray.shape) < 32:
        return []
    seeds = [s for s in _seeds(gray) if s[2] > 19 and s[3] > 0.5 and s[2] * s[3] > 12]
    if not seeds:
        return []
    found = []
    centers = []
    for score, seed, width, isolated in sorted(
        _measure(gray, seeds), key=lambda m: -m[0]
    ):
        x, y, r = seed[:3]
        if any(np.hypot(x - u, y - v) < max(r, w) for u, v, w in centers):
            continue
        if not _varied(gray, seed):
            continue
        centers.append((x, y, r))
        found.append(
            (score, _parts(gray, seed, width, seeds), RULE, {"double_edge": isolated})
        )
    return found
