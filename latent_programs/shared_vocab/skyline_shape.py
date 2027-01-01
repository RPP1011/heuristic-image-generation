"""Recover partial sky between structures or above a contrasting ridge.

The existing sky search expects most of the top row to be open and the
region above the horizon to be quiet and bright. Here a narrow opening
can be explained by an independently observed street, and a broad field
by a depth-dependent gradient even when the top of the frame is dark.
"""

import cv2 as cv
import numpy as np

from .sky_shape import polygon

STREET = {"road", "bus", "train", "truck", "car", "traffic_light", "stop_sign"}
ROOM = {
    "wall",
    "ceiling",
    "floor",
    "back_wall",
    "side_wall",
    "bed",
    "oven",
    "sink",
    "refrigerator",
    "toilet",
    "window_pane",
}


def _uprights(gray, rgb, street):
    """Require a broken roofline and sustained vertical detail around it."""
    h, w = gray.shape
    if (gray[: max(1, h // 17)] > 190).sum(1).max() < 0.04 * w:
        return
    blur = cv.GaussianBlur(gray, (3, 3), 0.55)
    dx = cv.Sobel(gray, cv.CV_32F, 1, 0) / 8
    dy = cv.Sobel(gray, cv.CV_32F, 0, 1) / 8
    vert = ((abs(dx) > 2 * abs(dy)) & (abs(dx) > 7)).mean()
    if vert < (0.135 if street else 0.15):
        return
    detail = cv.magnitude(dx, dy) > 7
    yy = np.arange(h)[:, None]
    candidates = []
    for cut in (173, 204):
        binary = (blur >= cut).astype("u1")
        kernel = np.ones((3, 3), "u1")
        binary = cv.morphologyEx(binary, cv.MORPH_CLOSE, kernel)
        binary = cv.morphologyEx(binary, cv.MORPH_OPEN, kernel)
        for c in cv.findContours(binary, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
            _, y, u, v = cv.boundingRect(c)
            if y > 0.08 * h or u < 0.1 * w or not 0.15 * h < v < 0.57 * h:
                continue
            narrow = u < 0.36 * w
            if narrow and (not street or v / h < u / w or vert < 0.16):
                continue
            if not street and u < 0.43 * w:
                continue
            area = cv.contourArea(c)
            if area < 0.012 * gray.size or not 0.29 < area / (u * v) < 0.83:
                continue
            a = cv.fillPoly(np.zeros_like(gray), [c], 1)
            inside = a > 0
            opening = inside[y : y + 5].sum() / (5 * u)
            if opening < (0.60 if street else 0.85):
                continue
            depth = (inside * yy).max(0)[inside.any(0)]
            if depth.std() < (0.23 if narrow else 0.12) * v:
                continue
            if not street and (abs(np.diff(depth)) > 2).mean() < 0.04:
                continue
            light = rgb[inside].astype("f")
            hue = (light[:, 2] - light[:, 0]).mean()
            # Permit a dark framing border only over a broad cool opening.
            if hue < -6 or (y > 0 and (hue < 16 or u < 0.63 * w)):
                continue
            bright = light.mean()
            if bright < light[: len(light) // 5].mean() - 10:
                continue
            foreground = (~inside) & (yy < h * 0.72)
            if bright - gray[foreground].mean() < 75 or detail[foreground].mean() < (
                0.50 if street else 0.59
            ):
                continue
            rim = (cv.dilate(a, np.ones((19, 19), "u1")) > 0) & ~inside & (yy >= y)
            if (
                not rim.any()
                or bright - gray[rim].mean() < (80 if street else 95)
                or detail[rim].mean() < (0.51 if street else 0.60)
            ):
                continue
            if not street and hue < 19:
                core = cv.erode(a, np.ones((5, 5), "u1")) > 0
                fine = abs(gray.astype("f") - cv.blur(gray.astype("f"), (3, 3)))
                if not core.any() or (fine[core] > 4).mean() > 0.055:
                    continue
            # The sides of a narrow gap continue past protruding eaves.
            outline = cv.convexHull(c) if narrow else c
            if y > 0:
                # Constrain framed openings to the upper run above the first facade.
                cool = rgb[:, :, 2].astype("f") - rgb[:, :, 0] > 8
                occupied = inside & cool
                columns = np.logical_and.accumulate(occupied[y + 2 :], axis=0).sum(0)
                columns = cv.medianBlur(columns[None].astype("u1"), 9)[0]
                actual = np.where(columns > 0)[0]
                if len(actual) < 0.47 * w:
                    continue
                a, b = actual[0], actual[-1] + 1
                q = polygon(columns[a:b] + 2) + [a, y]
                outline = q.astype("i4").reshape(-1, 1, 2)
            eps = 1.7
            q = cv.approxPolyDP(outline, eps, True)[:, 0]
            while len(q) > 12:
                eps *= 1.22
                q = cv.approxPolyDP(outline, eps, True)[:, 0]
            if (
                len(q) < 3
                or abs(cv.contourArea(q) - cv.contourArea(outline)) > 0.25 * area
            ):
                continue
            candidates.append(
                (area, q, {"vertical_edges": float(vert), "opening": float(opening)})
            )
    if candidates:
        _, q, meta = max(candidates, key=lambda d: d[0])
        return q, "top opening narrows between textured upright structures", meta


def _haze(gray, rgb):
    """Use a cool band for a proposal. Verify its gradient, shape and termination."""
    h, w = gray.shape
    r, g, b = rgb.astype("f").transpose(2, 0, 1)
    seed = (b > r + 24) & (b > g + 9) & (g > r + 6)
    if seed[: h // 6].mean() < 0.72:
        return
    # Repeating the upper field below the edge often means a crest in water.
    if seed[-h // 7 :].mean() > 0.5:
        return
    dx = cv.Sobel(gray, cv.CV_32F, 1, 0) / 8
    dy = cv.Sobel(gray, cv.CV_32F, 0, 1) / 8
    magnitude = cv.magnitude(dx, dy)
    filled = cv.morphologyEx(seed.astype("u1"), cv.MORPH_CLOSE, np.ones((7, 7), "u1"))
    # A mountainside in shadow can share the same hue. Stop at its texture.
    dense = cv.blur((magnitude > 7).astype("f"), (7, 7))
    barrier = filled == 0
    if (filled.min(0) > 0).mean() > 0.08:
        barrier |= dense > 0.52
    if barrier[: h // 6].mean() > 0.07:
        return
    depth = barrier.argmax(0)
    depth[~barrier.any(0)] = h
    depth = cv.medianBlur(depth[None].astype("u1"), 9)
    depth = cv.morphologyEx(depth, cv.MORPH_CLOSE, np.ones((1, 11), "u1"))[0].astype(
        int
    )
    if not 0.23 * h < depth.mean() < 0.78 * h or (depth > 0.91 * h).mean() > 0.10:
        return
    if (abs(np.diff(depth)) < 3).mean() < 0.84 or (depth > 0.18 * h).mean() < 0.77:
        return
    y = np.arange(h)[:, None]
    sky = y < depth
    if seed[sky].mean() < 0.89:
        return
    band = (y * 4) // depth.clip(1)
    curve = [gray[band == i].mean() for i in range(4)]
    gain = curve[-1] - curve[0]
    if gain < 29 or np.min(np.diff(curve)) < -4:
        return
    if (magnitude[sky] > 9).mean() > (0.29 if gain > 50 else 0.17) or (
        magnitude[~sky] > 9
    ).mean() < 0.12:
        return
    rim = (np.arange(-5, 6)[:, None] + depth).clip(0, h - 1)
    support = (magnitude[rim, np.arange(w)].max(0) > 9).mean()
    if support < 0.64:
        return
    return (
        polygon(depth),
        "rising illumination above a continuous foreground ridge",
        {"gradient": float(gain), "ridge": float(support)},
    )


def _through_foliage(gray, rgb):
    """Two bright openings below a common overhang suggest one occluded sky plane."""
    h, w = gray.shape
    red, green, blue = rgb.astype("f").transpose(2, 0, 1)
    bright = (gray > 205) & (blue >= red - 2) & (blue > green - 10)
    if bright.mean() < 0.07:
        return
    field = cv.morphologyEx(bright.astype("u1"), cv.MORPH_OPEN, np.ones((3, 3), "u1"))
    if field.any(0).mean() < 0.58:
        return
    sides = np.array([field[:, : w // 4].sum(1), field[:, -w // 4 :].sum(1)])
    shared = sides.min(0)
    both = shared > 0.13 * w / 4
    middle = field[:, w // 3 : 2 * w // 3].sum(1)
    if both.mean() < 0.12 or ((shared > middle) & both).mean() < 0.09:
        return
    top = both.argmax()
    bottom = h - both[::-1].argmax()
    if top < 0.18 * h or (gray[:top] < 160).mean() < 0.70:
        return
    # The two openings must be separate and bordered by vegetation.
    areas = cv.connectedComponentsWithStats(field)[2][1:, 4]
    groups = (areas > 0.003 * gray.size).sum()
    if groups < 2:
        return
    leaf = (green > blue + 12) & (green > red) & (gray < 202)
    fringe = cv.dilate(field, np.ones((13, 13), "u1")) - field
    if leaf[fringe > 0].mean() < 0.2 or leaf[:top].mean() < 0.1:
        return
    # Trace each side independently up to the overhang and down to the lower edge.
    y = np.arange(h)
    ranges = []
    for z in sides:
        valid = (z > 0.13 * w / 4) & (y > top - 0.24 * h) & (y < bottom + 0.12 * h)
        ranges.append((valid.argmax(), h - valid[::-1].argmax()))
    (left, base), (right, end) = ranges
    q = np.array([[0, left], [w, right], [w, end], [0, base]])
    return (
        q,
        "separated openings under continuous overhanging foliage",
        {"openings": int(groups)},
    )


def refine(rows, size, gray, rgb, *, trace=False):
    """Insert sky behind the existing scene, retaining all foreground ownership."""
    if len(rows) >= 96 or min(gray.shape) < 40:
        return rows
    roles = {a.get("role") for a, _, _ in rows}
    if "sky" in roles or roles & ROOM:
        return rows
    result = (
        _haze(gray, rgb)
        or _uprights(gray, rgb, bool(roles & STREET))
        or _through_foliage(gray, rgb)
    )
    if result is None:
        return rows
    q, rule, meta = result
    poly = np.asarray(q, dtype=float) / gray.shape[::-1]
    poly[poly < 0.003] = 0
    poly[poly > 0.99] = 1
    detail = {
        "method": "RGB rules",
        "rule": rule,
        "inferred_role": "sky",
        "uncertain": True,
        **meta,
    }
    added = ({"role": "sky", "form": "panel"}, poly * size, detail if trace else rule)
    return [added] + [
        ({**a, "parent": a["parent"] + 1} if "parent" in a else a, p, t)
        for a, p, t in rows
    ]
