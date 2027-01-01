"""Separate measured boxcars and loaded flatcars inside a rail proposal.

The four corners of the existing train give a projected vertical ruler.
Resampling is temporary. The output contains only named polygons with
local parent links, with no interpolation over unmeasured bays.
"""

import cv2 as cv
import numpy as np

from . import rail_shape


def _project(gray, train):
    """At each column map the train top to row 4 and ground contact to 44."""
    a, b, c, d = train
    x = np.arange(gray.shape[1])
    top = a[1] + (x - a[0]) * (b[1] - a[1]) / (b[0] - a[0])
    bottom = d[1] + (x - d[0]) * (c[1] - d[1]) / (c[0] - d[0])
    height = bottom - top
    y = top + np.arange(-4, 42)[:, None] * height / 40
    patch = cv.remap(
        gray,
        np.broadcast_to(x, y.shape).astype("f"),
        y.astype("f"),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    )
    return patch.astype("f"), top, height


def _roof(patch):
    """First persistent drop from sky to car. Suppress one-column poles."""
    sky = np.percentile(patch[:5], 75, axis=0)
    contrast = sky - patch[:18].min(0)
    dark = (patch[:18] < sky - 0.45 * contrast) & (contrast > 30)
    onset = np.where(dark.any(0), dark.argmax(0), 20)
    return cv.medianBlur(onset[None].astype("f"), 3)[0]


def _apertures(patch, height, left, right):
    """A deep, upright opening needs jambs, a header, and a distinct sill."""
    proposals = []
    width = patch.shape[1]
    for threshold in (18, 24, 30, 38, 46, 54):
        dark = (patch[3:40] < threshold).astype("u1")
        _, _, stats, _ = cv.connectedComponentsWithStats(dark)
        for x, y, w, h, area in stats[1:].tolist():
            y += 3
            u = x + w
            v = y + h
            local_height = height[(x + u) // 2]
            fill = area / (w * h)
            if not (
                left <= x < u <= right
                and local_height >= 9
                and 2 <= w <= min(24, 0.62 * local_height)
                and h >= 14
                and y <= 17
                and 24 <= v <= 37
                and fill >= 0.7
            ):
                continue
            region = patch[y:v, x:u]
            mean = region.mean()
            if (
                mean > 37
                or patch[y - 3 : y, x:u].mean() < mean + 28
                or patch[v : v + 4, x:u].mean() < mean + 16
            ):
                continue
            # A clipped door can have a missing edge only at the photo edge.
            if x and patch[y:v, max(0, x - 3) : x].mean() < mean + 25:
                continue
            if u < width and patch[y:v, u : u + 3].mean() < mean + 25:
                continue
            quality = fill + min(0.2, w / 25) + min(0.12, h / 180) - region.std() / 220
            proposals.append((quality, x, u, y, v))
    found = []
    for _, x, u, y, v in sorted(proposals, reverse=True):
        if not any(a < u and b > x for a, b, _, _ in found):
            found.append((x, u, y, v))
    return sorted(found)


def _boxcars(patch, height, left, right):
    """Only split the train at roof steps around a supported opening."""
    roof = _roof(patch)
    breaks = np.flatnonzero(abs(np.diff(roof)) >= 2) + 1
    cars = {}
    for x, u, y, v in _apertures(patch, height, left, right):
        before = breaks[breaks <= x]
        after = breaks[breaks >= u]
        a = int(before[-1]) if len(before) else left
        b = int(after[0]) if len(after) else right
        if (
            a < left
            or b > right
            or (a == x and x > 0)
            or (u == b and b < patch.shape[1])
        ):
            continue
        if not (max(8, (u - x) * 2.2) <= b - a <= 2.5 * height[(a + b) // 2]):
            continue
        cap = float(np.median(roof[a:b]))
        if cap > 13 or abs(cap - y) > 9:
            continue
        cars.setdefault((a, b, max(4, cap), 44), []).append((x, u, y, v))
    return cars


def _flatcar(patch, height, left, right):
    """Look for adjacent flat cargo faces with upright load edges.

    A smooth locomotive side can have one long panel. Require a second
    plane, strong seams on the ends and inside, and substantial variation
    between vertical strips of the load.
    """
    body = patch[10:27]
    variation = np.percentile(body, 90, axis=0) - np.percentile(body, 10, axis=0)
    pixels = np.flatnonzero(variation < 25)
    groups = np.split(pixels, np.flatnonzero(np.diff(pixels) > 3) + 1)
    planes = [
        (int(g[0]), int(g[-1]) + 1)
        for g in groups
        if len(g) >= 8 and g[0] >= left and g[-1] < right
    ]
    if len(planes) < 2:
        return None
    diff = body[:, 2:] - body[:, :-2]
    strength = abs(diff.mean(0))
    upright = ((diff > 0).mean(0) > 0.9) | ((diff < 0).mean(0) > 0.9)
    seams = np.pad(
        np.where((strength > diff.std(0) * 1.5) & upright, strength, 0), (1, 1)
    )

    def seam_at(x):
        radius = max(3, int(height[x] * 0.2))
        start = max(0, x - radius)
        return start + int(seams[start : x + radius + 1].argmax())

    best = 0
    result = None
    for j, (a, b) in enumerate(planes):
        for c, d in planes[j + 1 :]:
            if max(b - a, d - c) < 18 or c - b > max(12, (b - a + d - c) * 1.2):
                continue
            for m, n in ((a, c), (b - 1, d - 1)):
                low = seam_at(m)
                high = seam_at(n)
                if (
                    not left <= low < high < right
                    or high - low < 9
                    or min(seams[low], seams[high]) < 17
                ):
                    continue
                if (
                    high - low < 0.85 * height[low:high].mean()
                    or body[:, low:high].mean(0).std() < 18
                ):
                    continue
                middle = seams[low + 4 : high - 3].max()
                score = seams[low] + seams[high] + middle
                if middle > 17 and score > best:
                    best = score
                    result = (low, high, 4, 44)
    return result


def refine(gray, family):
    """Copy an existing train family, attaching any measured cars and doors."""
    train = family[0][1]
    left = round(train[0, 0])
    right = round(train[1, 0]) + 1
    patch, top, height = _project(gray, train)

    def polygon(measured):
        a, b, y, v = measured
        xs = np.clip([a, b, b, a], train[0, 0], train[1, 0])
        index = np.rint(xs).astype(int)
        ys = top[index] + height[index] * (np.asarray([y, y, v, v]) - 4) / 40
        return np.column_stack([xs, ys])

    cars = _boxcars(patch, height, left, right)
    if not cars:
        platform = _flatcar(patch, height, left, right)
        if platform:
            cars[platform] = []
    out = list(family)
    for car, doors in cars.items():
        parent = len(out)
        out.append(("freight_car", polygon(car)))
        for door in doors:
            out.append(("cargo_door", polygon(door), parent))
    return out


def propose(gray):
    """Preserve rail_shape's scores, root polygons and pre-existing parts."""
    for score, family in rail_shape.propose(gray):
        yield score, refine(gray, family)
