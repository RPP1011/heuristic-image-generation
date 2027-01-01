"""Recover visible figures at the scale of each local head and shoulder peak."""

import json
from functools import lru_cache

import cv2 as cv
import numpy as np

from . import near_shape, profile_shape, relative_shape

MINIMUM = 3.65
BODY_WIDTH = 2.32
RULE = "crown supported by visible torso"


def luminance(image):
    scale = min(1, 448 / max(image.shape[:2]))
    small = cv.resize(image, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    return cv.cvtColor(small, cv.COLOR_RGB2GRAY)


def scan(g, minimum=MINIMUM):
    a, b = profile_shape.tables()
    template = b + 0.35 * a
    out = []
    for raw, x, y, d, patch in profile_shape.candidates(
        g, template, minimum=minimum, limit=14, scales=profile_shape.SCALES[:11]
    ):
        f = patch * template
        out.append(
            [
                round(raw, 6),
                x + 0.5,
                y + 0.5,
                d,
                *[float(u.sum()) for u in (f[:4], f[4:7], f[7:])],
            ]
        )
    return np.asarray(out).reshape(-1, 7)


def describe(g, rows):
    """Check the head separately from its attachment and the extent below it."""
    s, x, y, d, crown, jaw, shoulders = rows.T
    comparisons = np.array(
        [
            relative_shape.votes(g, u - 0.5, v - 0.5, a)
            for u, v, a in zip(x, y, d, strict=True)
        ]
    )
    h, w = g.shape
    room = (h - y) / d
    summary = [
        s,
        crown,
        jaw,
        shoulders,
        d,
        room,
        np.minimum(x, w - x) / d,
        comparisons.sum(1),
        s + 0.18 * comparisons.sum(1),
    ]
    summary.extend(a.sum(1) for a in np.array_split(comparisons, 8, axis=1))
    body = near_shape.describe(g, np.column_stack([x, y - 0.56 * d, 6.85 * d]))
    # Follow opposing edges out from the center. Compare with the same
    # structure above the crown and below the expected stance.
    mx = np.broadcast_to(
        x[:, None, None] - 0.5 + d[:, None, None] * np.arange(-25, 26) / 10,
        (len(rows), 106, 51),
    ).astype("f")
    my = np.broadcast_to(
        y[:, None, None] - 0.5 + d[:, None, None] * (np.arange(106)[:, None] - 16) / 10,
        (len(rows), 106, 51),
    ).astype("f")
    z = cv.remap(
        g,
        mx.reshape(-1, 51),
        my.reshape(-1, 51),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    ).astype("f")
    z = cv.GaussianBlur(z, (5, 5), 1).reshape(-1, 106, 51)
    dx = z[:, 1:-1, 2:] - z[:, 1:-1, :-2]
    dy = z[:, 2:, 1:-1] - z[:, :-2, 1:-1]
    for start, end, r in [
        (2, 9, 6),
        (10, 19, 5),
        (20, 26, 8),
        (26, 40, 10),
        (40, 54, 10),
        (54, 68, 9),
        (68, 82, 8),
        (82, 100, 9),
    ]:
        edge = dx[:, start:end]
        cross = dy[:, start:end]
        mid = slice(24 - r // 2, 25 + r // 2)
        side = (abs(edge[:, :, :6]) + abs(edge[:, :, -6:])).mean((1, 2)) * 0.5
        line = edge.mean(1)
        a = line[:, 24 - 2 * r : 24 - r // 2][:, ::-1]
        b = -line[:, 25 + r // 2 : 25 + 2 * r]
        # Opposite edge signs indicate an enclosed region. Measure offset as
        # well as width, so a leaning person can have an off-center torso.
        l = abs(a).argmax(1) + 1 + r // 2
        u = abs(b).argmax(1) + 1 + r // 2
        pair = np.maximum(
            np.minimum(a.max(1), b.max(1)), np.minimum(-a.min(1), -b.min(1))
        )
        peak = np.maximum(abs(a).max(1), abs(b).max(1))
        center = abs(edge[:, :, mid]).mean((1, 2))
        summary.extend(
            [
                pair / (peak + 3),
                pair / (side + 4),
                peak / (center + 4),
                l + u,
                u - l,
                abs(cross[:, :, mid].mean(2)).max(1) / (side + 4),
                abs(cross[:, :, mid]).mean((1, 2)) / (center + 4),
            ]
        )
    return np.column_stack([*summary, body]).astype("f")


@lru_cache(maxsize=1)
def parameters():
    return json.loads((profile_shape.HERE / "gait_votes.json").read_bytes())


def scores(features):
    model = parameters()
    # Manual torso widths omit the arms. Keep a common envelope for the
    # whole visible subject while measuring height and lateral shift.
    return np.column_stack(
        [
            near_shape.evaluate(features, model),
            near_shape.evaluate(features, model["height"]),
            np.full(len(features), BODY_WIDTH),
            near_shape.evaluate(features, model["shift"]),
        ]
    )


def outline(shape, peak, extent):
    """Taper shoulders and feet in head units. Clip the visible figure to the frame."""
    _, x, y, d, *_ = peak
    bottom, width, shift = extent
    width = np.clip(width, 1.3, 3.4)
    bottom = np.clip(bottom, 1.15, 8.5)
    shift = np.clip(shift, -0.8, 0.8)
    radius = width * 0.5

    def poly(points):
        return np.clip((np.array(points) * d + [x, y]) / shape[::-1], 0, 1)

    head = poly(
        [
            (-0.50, -0.16),
            (-0.33, -0.51),
            (0, -0.58),
            (0.36, -0.48),
            (0.50, -0.12),
            (0.43, 0.26),
            (0.23, 0.55),
            (-0.24, 0.55),
            (-0.44, 0.23),
        ]
    )

    def side(sign):
        return [
            (sign * 0.32, 0.31),
            (shift * 0.65 + sign * radius * 0.87, min(0.77, bottom * 0.65)),
            (shift + sign * radius, min(1.67, bottom * 0.76)),
            (shift + sign * radius * 0.91, min(3.15, bottom * 0.88)),
            (shift + sign * radius * (0.67 if bottom > 4.6 else 0.86), bottom),
        ]

    body = poly(side(-1) + side(1)[::-1])
    return [("person", body), ("person_head", head)]


def select(shape, peaks, values, *, gray=None):
    found = []
    for peak, (score, *extent) in zip(peaks, values, strict=True):
        if score < 0.4 or peak[0] < MINIMUM:
            continue
        _, x, y, d, *_ = peak
        room = (shape[0] - y) / d
        # Extra support for people truncated by the lower edge, where the
        # leg and foot measurements have no data. Keep the test local.
        clipped = (
            1.8 <= room <= 4.5
            and extent[0] >= 0.85 * room
            and gray is not None
            and shoulder_spread(gray, peak) >= 12
        )
        peer = any(
            other[0] >= 1
            and 0.65 * d <= q[3] <= 1.55 * d
            and d < abs(x - q[1]) < 6 * d
            and abs(y - q[2]) < 1.25 * d
            for q, other in zip(peaks, values, strict=True)
        )
        if score < 1.5 and not clipped and not (score >= 1 and peer):
            continue
        if clipped:
            extent[0] = room
        parts = outline(shape, peak, extent)
        if min(cv.contourArea(q.astype("f")) for _, q in parts) < 1e-6:
            continue
        found.append(
            (
                float(score),
                parts,
                {
                    "edge_score": round(float(peak[0]), 5),
                    "clipped_flank": bool(clipped),
                    "neighbor": bool(peer),
                    "visible_body_in_head_units": [round(float(v), 3) for v in extent],
                },
            )
        )
    return sorted(found, key=lambda r: -r[0])


def detect(image):
    if min(image.shape[:2]) < 24:
        return []
    g = luminance(image)
    peaks = scan(g)
    if not len(peaks):
        return []
    return select(g.shape, peaks, scores(describe(g, peaks)), gray=g)


def insertion_index(rows, *, scenery=False):
    """Find the first foreground claim that would occlude an upright figure."""
    surfaces = {
        "sky",
        "water",
        "floor",
        "wall",
        "ground",
        "ceiling",
        "window",
        "window_pane",
        "horizontal_slats",
        "bed",
        "dining_table",
        "boat",
        "tv",
    }
    if scenery:
        surfaces.update({"outfield_grass", "infield_dirt", "canopy"})
    return next(
        (
            i
            for i, (p, q, t) in enumerate(rows)
            if "parent" not in p
            and p.get("role") not in surfaces
            and not (scenery and "role" not in p and p.get("form") == "panel")
        ),
        len(rows),
    )


def insert(rows, size, found, *, trace=False, rule=RULE, scenery=False):
    """Keep the linked head and body behind prior foreground observations."""
    from .object_shapes import FORMS, duplicate_person, reindex

    if not found:
        return rows
    added = []
    for score, parts, details in found:
        base = len(rows) + len(added)
        if base + len(parts) > 96 or duplicate_person(rows + added, parts[1][1] * size):
            continue
        for j, (role, q) in enumerate(parts):
            part = {"form": FORMS[role], "role": role}
            if j:
                part["parent"] = base
            info = (
                {
                    "method": "RGB rules",
                    "inferred_role": role,
                    "rule": rule,
                    "fit": round(score, 5),
                    "uncertain": True,
                    **details,
                }
                if trace
                else rule
            )
            added.append((part, q * size, info))
    if not added:
        return rows
    index = insertion_index(rows, scenery=scenery)
    return reindex(
        rows + added,
        [
            *range(index),
            *range(len(rows), len(rows) + len(added)),
            *range(index, len(rows)),
        ],
    )


def shoulder_spread(g, peak):
    """A clipped body needs a crown and at least one widening continuous flank."""
    _, x, y, d, *_ = peak
    u, v = np.meshgrid(np.arange(-32, 33) / 16, np.arange(-16, 32) / 16)
    patch = cv.remap(
        g,
        (x - 0.5 + d * u).astype("f"),
        (y - 0.5 + d * v).astype("f"),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    ).astype("f")
    a = cv.GaussianBlur(patch, (7, 7), 1.5)
    cross = a[10:18, 28:37] - a[4:12, 28:37]
    means = cross.mean(1)
    crown = means[abs(means).argmax()]
    if abs(crown) < 12:
        return 0.0
    side = (a[:, 4:] - a[:, :-4]) * np.sign(crown)
    scores = []
    for edge in (side, -side[:, ::-1]):
        scalp = edge[12:19, 17:26].mean(0)
        shoulder = edge[28:44, 5:20]
        flank = shoulder.mean(0)
        k = flank.argmax()
        if k + 5 + 3 >= 17 + scalp.argmax():
            continue
        scores.append(
            min(
                scalp.max(), flank[k], np.percentile(shoulder[:, k], 25) * 2, abs(crown)
            )
        )
    return float(max(scores, default=0.0))
