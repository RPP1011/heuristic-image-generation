"""Resolve foreshortened walls, floor returns, and furniture below displays.

The cue shared by each test is a horizontal rail meeting an upright.
Work in thumbnail coordinates, then insert supports behind the objects
which occlude them. A coarse wall may split into two visible surfaces.
"""

import cv2 as cv
import numpy as np


def _lines(gray):
    # A faint crease can be split into fragments on the raw input.
    # Merge candidates from normal, high pass, and lifted exposures.
    upright = []
    transverse = []
    detail = cv.addWeighted(gray, 4, cv.GaussianBlur(gray, (9, 9), 2), -4, 128)
    for field in (gray, detail, cv.convertScaleAbs(gray, alpha=1.15)):
        segments = cv.createLineSegmentDetector().detect(field)[0]
        if segments is None:
            continue
        for line in segments.reshape(-1, 4):
            x, y, u, v = map(float, line)
            if y > v:
                x, y, u, v = u, v, x, y
            if v - y >= 0.16 * len(gray) and abs(u - x) < 0.55 * (v - y):
                tilt = (u - x) / (v - y)
                upright.append((x + 0.5 - y * tilt, tilt, y, v))
            if abs(u - x) >= 0.10 * gray.shape[1] and v - y < 0.25 * abs(u - x):
                transverse.append(
                    (min(x, u), max(x, u), y - x * (v - y) / (u - x), (v - y) / (u - x))
                )
    return upright, transverse


def _returns(g, up, across):
    """Follow two converging slopes to a transverse wall and floor joint."""
    h, w = g.shape
    for x, t, y, v in up:
        if y > 0.07 * h or not -0.5 < t < -0.08 or not 0.73 * w < x < 0.99 * w:
            continue
        for a, d, p, q in up:
            if (
                d < 0.09
                or p > v + 0.12 * h
                or p < v - 6
                or q - p < 0.31 * h
                or q < 0.73 * h
            ):
                continue
            foot = (x - a) / (d - t)
            edge = x + t * foot
            if (
                abs(foot - v) > 0.08 * h
                or not 0.2 * h < foot < 0.66 * h
                or edge < 0.64 * w
            ):
                continue
            if a + d * q < 0.89 * w:
                continue
            if (w - a) / d <= foot:
                continue
            for start, stop, b, s in across:
                if (
                    stop - start < 0.19 * w
                    or stop > edge + 5
                    or abs(b + edge * s - foot) > 0.07 * h
                ):
                    continue
                yield (
                    stop - start,
                    [[0, 0], [x, 0], [edge, foot], [0, b]],
                    [[x, 0], [w, 0], [w, min(h, (w - a) / d)], [edge, foot]],
                )


def _frames(g, up, across):
    """A crease and two longer near-parallel jamb edges with a cross rail."""
    h, w = g.shape
    for x, t, y, v in up:
        if y > 0.14 * h or abs(t) > 0.18 or not 0.58 * w < x < 0.87 * w or v < 0.37 * h:
            continue
        for a, d, p, q in up:
            if (
                p > 0.08 * h
                or abs(d) > 0.15
                or q < 0.52 * h
                or a - x < 0.115 * w
                or a < 0.77 * w
            ):
                continue
            for b, c, j, k in up:
                if (
                    not 3 < b - a < 0.075 * w
                    or b > w - 4
                    or abs(d - c) > 0.055
                    or j > 0.14 * h
                    or k < 0.5 * h
                ):
                    continue
                if not 2.6 < b - a + (c - d) * k < 0.08 * w:
                    continue
                for start, stop, z, s in across:
                    if (
                        start > x + 0.04 * w
                        or start < x - 0.16 * w
                        or stop < a - 0.11 * w
                        or abs(s) > 0.16
                    ):
                        continue
                    foot = z + s * x
                    if (
                        not v - 4 < foot < v + 0.13 * h
                        or not 0.38 * h < foot < 0.66 * h
                        or q < foot
                    ):
                        continue
                    low = max(q, k)
                    xx = x + t * foot
                    left_edge = a + d * low
                    right_edge = b + c * low
                    if not xx + 3 < left_edge < right_edge < w - 1:
                        continue
                    score = q - p + k - j + v - y + stop - start - abs(foot - v)
                    yield (
                        score,
                        [[0, 0], [x, 0], [xx, foot], [0, low]],
                        [[x, 0], [a, 0], [left_edge, low], [xx, foot]],
                        [[a, 0], [b, 0], [right_edge, low], [left_edge, low]],
                        [[b, 0], [w, 0], [w, low], [right_edge, low]],
                    )


ANCHORS = {
    "tv",
    "window",
    "toilet",
    "sink",
    "bookcase",
    "bed",
    "wall",
    "floor",
    "oven",
    "window_blinds",
    "laptop",
}


def _candidates(g):
    smooth = cv.GaussianBlur(g, (3, 3), 0.6)
    spread = cv.dilate(smooth, None) - cv.erode(smooth, None)
    if (spread[: len(g) // 5] < 14).mean() < 0.65:
        return
    up, across = _lines(g)
    for inv in (False, True):
        if inv:
            w = g.shape[1]
            up = [(w - x, -t, y, v) for x, t, y, v in up]
            across = [(w - u, w - x, b + w * t, -t) for x, u, b, t in across]
        for key, fn in [("return", _returns), ("frame", _frames)]:
            for score, *panels in fn(g, up, across):
                q = np.asarray(panels)
                if inv:
                    q[:, :, 0] = g.shape[1] - q[:, :, 0]
                yield score, key, q


def _tiled(gray, foot):
    """Repeated closed faces in at least two rows and columns below the corner."""
    pattern = cv.adaptiveThreshold(
        gray, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, 21, 4
    )
    parts = []
    for contour in cv.findContours(pattern, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv.boundingRect(contour)
        if (
            y <= foot
            or min(w, h) < 8
            or not 0.68 < w / h < 1.6
            or cv.contourArea(contour) < 0.54 * w * h
        ):
            continue
        parts.append((x + w / 2, y + h / 2, w, h))
    # A single stack of motifs could be a patterned object. Look
    # for a second sequence of comparable pitch and width.
    if len(parts) < 5:
        return False
    arr = np.array(parts)
    for x, y, w, h in parts:
        nearby = arr[(abs(arr[:, 2] - w) < 0.36 * w) & (abs(arr[:, 3] - h) < 0.38 * h)]
        dx, dy = nearby[:, 0] - x, nearby[:, 1] - y
        if (
            sum((abs(dx) < 0.55 * w) & (abs(dy) > 0.75 * h)) >= 2
            and sum((abs(dy) < 0.55 * h) & (abs(dx) > 0.75 * w)) >= 2
        ):
            return True
    return False


def _measure(q, field):
    m = cv.fillPoly(np.zeros_like(field), [np.rint(q).astype("i4")], 1)
    return field[m > 0]


def _room(gray):
    spread = cv.dilate(gray, None) - cv.erode(gray, None)
    for score, key, q in _candidates(gray):
        back, side = q[:2]
        if (_measure(back, spread) < 14).mean() < 0.61:
            continue
        flat = (_measure(side, spread) < 14).mean()
        if key == "frame":
            # A textured area spanning both sides of a mullion can be
            # an opening instead of a solid side wall and a door.
            post, beyond = q[2:]
            center, trim, inside, base = [
                np.median(_measure(k, gray)) for k in (side, post, beyond, back)
            ]
            if flat < 0.36 and min(inside, center) > base + 37:
                aperture = np.array([side[0], beyond[1], beyond[2], side[3]])
                yield score, [("window", aperture)]
                continue
            if flat < 0.62 or min(inside, center) - trim < 13:
                continue
            yield (
                score,
                [
                    ("back_wall", back),
                    ("side_wall", side),
                    ("door_frame", post),
                    ("doorway", beyond),
                ],
            )
        elif flat > 0.64:
            surfaces = [("back_wall", back), ("side_wall", side)]
            if _tiled(gray, back[2, 1]):
                bottom = len(gray)
                tile = np.array(
                    [
                        back[3],
                        back[2],
                        side[2],
                        [side[2, 0], bottom],
                        [back[0, 0], bottom],
                    ]
                )
                if side[2, 1] == bottom:
                    tile = np.delete(tile, 3, axis=0)
                surfaces.append(("tile_floor", tile))
            yield score, surfaces


FORMS = {
    "desk": "bark",
    "tv_cabinet": "wood",
    "monitor_shelf": "wood",
    "window": "frame",
    "back_wall": "plaster",
    "side_wall": "plaster",
    "door_frame": "frame",
    "doorway": "support",
    "tile_floor": "clay",
}


def refine(rows, size, gray, *, trace=False):
    """Resolve a single room plane into adjacent faces without moving objects."""
    from .object_shapes import reindex

    roles = {a.get("role") for a, q, t in rows}
    if (
        min(gray.shape) < 65
        or not ANCHORS.intersection(roles)
        or {"back_wall", "side_wall"}.intersection(roles)
    ):
        return rows
    choice = max(_room(gray), key=lambda item: item[0], default=None)
    panels = choice[1] if choice else []
    removals = []
    if panels and panels[0][0] == "window":
        if "window" in roles:
            panels = []
    elif panels:
        removals = [i for i, (a, q, t) in enumerate(rows) if a.get("role") == "wall"]
        if len(removals) > 1 or any(a.get("parent") in removals for a, q, t in rows):
            return rows
        if removals:
            # A detached wall elsewhere in the room cannot be replaced
            # by these new measures, even if it has the same role.
            a, old, _ = rows[removals[0]]
            prior = np.asarray(old) * gray.shape[::-1] / size
            mask = cv.fillPoly(
                np.zeros_like(gray),
                [np.rint(p).astype("i4") for role, p in panels[:2]],
                1,
            )
            overlap = _measure(prior, mask)
            if "parent" in a or not len(overlap) or overlap.mean() < 0.68:
                return rows
    room_count = len(panels)
    panels = panels + list(_support(rows, size, gray))
    if not panels:
        return rows
    if len(rows) + len(panels) - len(removals) > 96:
        return rows
    additions = []
    for role, q in panels:
        poly = np.clip(q / gray.shape[::-1], 0, 1) * size
        part = {"role": role, "form": FORMS[role]}
        rule = (
            "screen support"
            if role in {"desk", "monitor_shelf", "tv_cabinet"}
            else "wall crease meeting a floor return or framed opening"
        )
        info = (
            {
                "method": "room junctions",
                "rule": rule,
                "inferred_role": role,
                "uncertain": True,
            }
            if trace
            else rule
        )
        additions.append((part, poly, info))
    # A desk can cover a small part of its backing plane. Preserve
    # appliances, people, and every other foreground object's priority.
    order = [i for i in range(len(rows)) if i not in removals]
    behind = {
        "wall",
        "window",
        "window_pane",
        "floor",
        "ceiling",
        "window_sill",
        "window_mullion",
    }
    pivot = next(
        (k for k, i in enumerate(order) if rows[i][0].get("role") not in behind),
        len(order),
    )
    new = list(range(len(rows), len(rows) + len(additions)))
    return reindex(
        rows + additions,
        new[:room_count] + order[:pivot] + new[room_count:] + order[pivot:],
    )


def _support(rows, size, gray):
    h, w = gray.shape
    roles = {a.get("role") for a, q, t in rows}
    if roles.intersection({"desk", "tv_cabinet", "monitor_shelf"}):
        return
    screens = [q for a, q, t in rows if a.get("role") == "tv"]
    if len(screens) != 1:
        return
    q = np.asarray(screens[0]) * [w, h] / size
    left_edge = q[:, 0].min()
    right_edge, b = q.max(0)
    d = right_edge - left_edge
    mid = (left_edge + right_edge) / 2
    _, across = _lines(gray)
    lines = [
        (x, u, z + s * mid, s)
        for x, u, z, s in across
        if abs(s) < 0.17 and b - 3 <= z + s * mid <= min(h, b + d)
    ]
    center = [(x, u, y, s) for x, u, y, s in lines if x < mid < u]
    if "bed" in roles:
        # A narrow cabinet front has a lower rail spanning the screen
        # and a parallel lip meeting its casing.
        bottom = [
            (x, u, y, s)
            for x, u, y, s in center
            if left_edge - 0.26 * d < x < left_edge + 0.04 * d
            and right_edge - 0.04 * d < u < right_edge + 0.26 * d
            and b + 0.17 * d < y < b + 0.5 * d
        ]
        if not bottom:
            return
        x, u, y, s = max(bottom, key=lambda a: a[1] - a[0])
        if not any(
            abs(z - b) < 0.09 * d and p < x + 0.4 * d and a > u - 0.4 * d
            for p, a, z, k in center
        ):
            return
        yield (
            "tv_cabinet",
            np.array(
                [[x, b], [u, b], [u, y + (u - mid) * s + 1], [x, y + (x - mid) * s + 1]]
            ),
        )
        return
    if not roles.intersection({"monitor_stand", "laptop"}):
        return
    lips = [
        (x, u, y, s)
        for x, u, y, s in center
        if x < left_edge + 0.1 * d
        and u > right_edge - 0.1 * d
        and u - x > 1.25 * d
        and y > b + 0.36 * d
    ]
    if not lips:
        return
    x, u, y, s = max(lips, key=lambda a: a[1] - a[0])
    # A stand or intermediate rail has an observable lateral endpoint.
    # Stripes that cross both frame edges give no such evidence.
    supports = [
        (p, a, z, k)
        for p, a, z, k in lines
        if (p > 0.04 * w or a < 0.96 * w)
        and p < mid + 0.25 * d
        and a > mid - 0.25 * d
        and a - p > 0.36 * d
        and b + 0.1 * d < z < min(y - 0.10 * d, b + 0.5 * d)
    ]
    if not supports:
        return
    foot = max(supports, key=lambda a: a[1] - a[0])[2]
    left, right = x, u
    computers = []
    for a, q, t in rows:
        if a.get("role") != "laptop":
            continue
        q = np.asarray(q) * [w, h] / size
        if foot - 0.2 * d < max(q[:, 1]) < y + 5:
            computers.append((min(q[:, 0]), max(q[:, 0])))
            left = min(left, min(q[:, 0]))
            right = max(right, max(q[:, 0]))
    x0 = max(0, left - 0.25 * d)
    x1 = min(w, right + 0.25 * d)
    lower = min(h, y + 0.07 * d)
    if lower - foot < 0.13 * d:
        return
    yield "desk", np.array([[x0, foot], [x1, foot], [x1, lower], [x0, lower]])
    if "monitor_stand" in roles:
        ledge = [
            (p, a)
            for p, a, z, k in lines
            if foot - 0.20 * d < z < foot + 0.09 * d
            and p > left_edge - 1.1 * d
            and a < right_edge + 1.1 * d
        ]
        # A laptop base can produce a parallel edge just beside a shelf.
        ledge = [
            (p, a)
            for p, a in ledge
            if not any(min(a, hi) - max(p, lo) > 0.35 * (a - p) for lo, hi in computers)
        ]
        if not ledge:
            return
        a = min(p for p, q in ledge)
        c = max(q for p, q in ledge)
        if c - a > 1.3 * d:
            yield (
                "monitor_shelf",
                np.array(
                    [[a, foot - 0.18 * d], [c, foot - 0.18 * d], [c, foot], [a, foot]]
                ),
            )
