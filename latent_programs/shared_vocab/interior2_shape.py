"""Trace the horizontal runs above and beside an under-counter oven.

An oven alone is insufficient. Two independently supported worktop edges
and a parallel upper rail must span the space to either side. A base panel
requires further evidence below the counter. All additions are placed
behind the observed appliances.
"""

import cv2 as cv
import numpy as np

FORMS = {
    "countertop": "slab",
    "wall": "plaster",
    "backsplash": "plaster",
    "upper_cabinets": "wood",
    "cabinet": "inset",
    "base_cabinets": "wood",
}


def _lines(gray):
    segments = cv.createLineSegmentDetector().detect(gray)[0]
    if segments is None:
        return [], []
    result = []
    for axis in [0, 1]:
        lines = []
        for seg in segments.reshape(-1, 4):
            x, y, u, v = map(float, seg if axis == 0 else seg[[1, 0, 3, 2]])
            if u < x:
                x, y, u, v = u, v, x, y
            if u - x >= 9 and abs(y - v) <= 0.18 * (u - x):
                lines.append((x, u, (y + v) / 2))
        result.append(lines)
    return result


def _rails(horiz, door_left, door_right):
    """Look for separate supported edges to left and right of opening."""
    d = door_right - door_left
    for x, u, y in horiz:
        if x > door_left - 0.36 * d or abs(u - door_left) > 0.8 * d:
            continue
        for a, b, v in horiz:
            if (
                a < u - 0.15 * d
                or b < door_right + 0.36 * d
                or abs(a - door_right) > 0.8 * d
                or abs(v - y) > 0.37 * d
            ):
                continue
            yield (x, b, y, v)


def _box(x, y, door_right, b):
    return np.array([[x, y], [door_right, y], [door_right, b], [x, b]], float)


def _proposal(gray, door):
    w = gray.shape[1]
    door_left, t, door_right, b = door
    d = door_right - door_left
    if not (d > 0.13 * w and 0.5 * d < b - t < 1.2 * d):
        return
    hori, vertical = _lines(gray)
    rails = list(_rails(hori, door_left, door_right))

    def score(q):
        x, z, y, v = q
        return z - x - abs(y - v)

    combinations = []
    for ctr in rails:
        a, z, y, v = ctr
        if not -0.64 * d < (y + v) / 2 - t < 0.09 * d:
            continue
        for top in rails:
            x, u, j, k = top
            if not (0.42 * d < y - j < 1.4 * d and 0.42 * d < v - k < 1.4 * d):
                continue
            if min(z, u) - max(a, x) < 1.65 * d:
                continue
            fit = (
                score(ctr)
                + score(top)
                - abs((v - y) - (k - j))
                - 2 * abs(t - (y + v) / 2)
                - 0.6 * (abs(a - x) + abs(z - u))
            )
            combinations.append((fit, ctr, top))
    if not combinations:
        return
    _, (a, z, y, v), (x, u, j, k) = max(combinations)
    # A run meeting the frame can extend to it. An appliance jamb
    # interrupts the run if supported above or below the worktop.
    left = min(a, x)
    right = max(z, u)
    left = 0 if left < 0.28 * d else left
    right = w if w - right < 0.28 * d else right
    outside = []
    for base, sign in [(left, -1), (right, 1)]:
        agree = [
            c
            for p, s, c in vertical
            if -0.28 * d < (c - base) * sign < 0.35 * d
            and s > min(j, k)
            and p < max(v, y) + 0.35 * d
        ]
        outside.append(min(agree, key=lambda c: abs(c - base)) if agree else base)
    left, right = outside
    if right - left < 1.75 * d or min(door_left - left, right - door_right) < 0.26 * d:
        return
    middle = (j + k) / 2
    uprights = [
        (p, s, c)
        for p, s, c in vertical
        if left - 3 <= c <= right + 3
        and abs(s - middle) < 0.25 * d
        and p < middle - 0.36 * d
    ]
    front = (y + v) / 2
    panels = len(uprights) >= 4
    yield (
        ("backsplash" if panels else "wall"),
        np.array([[left, j], [right, k], [right, v], [left, y]]),
    )
    if panels:
        top_y = min(u[0] for u in uprights)
        if top_y < 0.25 * d:
            top_y = 0
        # An inset between paired posts should stay out of the cabinet
        # outline when a header above it also spans the opening.
        inset = [
            (p, s, c)
            for p, s, c in hori
            if top_y + 0.1 * d < c < middle - 0.25 * d
            and abs((s + p - door_left - door_right) / 2) < 0.25 * d
            and 0.65 * d < s - p < 1.65 * d
            and all(
                any(
                    abs(post - side) < 0.25 * d
                    and a < middle - 0.30 * d
                    and z > middle - 0.45 * d
                    for a, z, post in vertical
                )
                for side in (p, s)
            )
            and p > left
            and s < right
        ]
        notch = []
        if inset:
            i0, i1, level = min(inset, key=lambda q: q[2])
            notch = [[i1, k], [i1, level], [i0, level], [i0, j]]
        yield (
            "upper_cabinets",
            np.array([[left, top_y], [right, top_y], [right, k], *notch, [left, j]]),
        )
    # Distinguish the run of lower units under a repeated upper row
    # from a single bay with its own upright and lower rail.
    for x0, x1, y0 in [(left, door_left, y), (door_right, right, v)]:
        if b - y0 < 0.32 * d:
            continue
        posts = [
            c
            for p, s, c in vertical
            if x0 - 0.15 * d < c < x1 + 0.15 * d
            and abs(p - y0) < 0.62 * d
            and s > y0 + 0.4 * d
        ]
        lower = [
            (p, s, c)
            for p, s, c in hori
            if abs(c - b) < 0.34 * d and min(x1, s) - max(x0, p) > 0.26 * d
        ]

        if panels:
            if not posts and not any(
                y0 + 0.15 * d < c < b and min(x1, s) - max(x0, p) > 0.35 * d
                for p, s, c in hori
            ):
                continue
            crossing = [
                c
                for p, s, c in hori
                if y0 + 0.37 * d < c < b
                and p < x0 + 0.5 * (x1 - x0) < s
                and s - p > 0.67 * (x1 - x0)
            ]
            yield "base_cabinets", _box(x0, y0 + 2, x1, min(crossing, default=b))
        elif lower and posts:
            inner = door_left if x1 == door_left else door_right
            edge = min(lower, key=lambda q: min(abs(q[0] - inner), abs(q[1] - inner)))
            p, s, foot = edge
            if x1 == door_left:
                x0 = max(x0, p - 0.12 * d)
            else:
                x1 = min(x1, s + 0.12 * d)
            yield "cabinet", _box(x0, y0 + 1, x1, foot)

    if panels:
        yield (
            "countertop",
            np.array(
                [
                    [left, y - 0.06 * d],
                    [door_left, front - 0.10 * d],
                    [right, v - 0.06 * d],
                    [right, v + 0.10 * d],
                    [door_right, front + 0.06 * d],
                    [left, y + 0.10 * d],
                ]
            ),
        )


def refine(rows, size, gray, image=None, *, trace=False):
    """Insert the kitchen runs before the appliances that occlude them."""
    from .object_shapes import reindex

    if len(rows) >= 96:
        return rows
    stoves = [j for j, (a, q, t) in enumerate(rows) if a.get("role") == "oven"]
    if len(stoves) != 1:
        return rows
    doors = [
        np.asarray(q) * gray.shape[::-1] / size
        for a, q, t in rows
        if a.get("role") == "oven_door" and a.get("parent") == stoves[0]
    ]
    if len(doors) != 1:
        return rows
    door = doors[0]
    box = np.r_[door.min(0), door.max(0)]
    if (
        box[2] - box[0]
        < 0.70 * np.ptp(np.asarray(rows[stoves[0]][1])[:, 0]) * gray.shape[1] / size[0]
    ):
        return rows
    prior = {a.get("role") for a, q, t in rows}
    additions = []
    proposals = list(_proposal(gray, box))
    if not proposals:
        # Raster line extraction is scan-direction dependent.
        w = gray.shape[1]
        reflected = np.array([w - box[2], box[1], w - box[0], box[3]])
        proposals = [
            (role, q * [-1, 1] + [w, 0])
            for role, q in _proposal(cv.flip(gray, 1), reflected)
        ]
    for role, q in proposals:
        if role in prior or len(rows) + len(additions) >= 96:
            continue
        part = {"form": FORMS[role], "role": role}
        poly = np.clip(q / gray.shape[::-1], 0, 1) * size
        rule = "worktop and parallel upper rail extending on both sides of an oven"
        info = (
            {
                "method": "appliance and parallel edge rules",
                "rule": rule,
                "uncertain": True,
                "inferred_role": role,
            }
            if trace
            else rule
        )
        additions.append((part, poly, info))
    if not additions:
        return rows
    return reindex(
        rows + additions,
        list(range(len(rows), len(rows) + len(additions))) + list(range(len(rows))),
    )
