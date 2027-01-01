"""Find a filled dish from an open, possibly frame-truncated rim.

The contour search can also propose a rectangular carton or a wheel. Confirm
the two edges of a bright rim along separate grayscale spokes. A shallow
dish and a deep bowl can give the same response, so leave the depth unknown.
"""

import cv2 as cv
import numpy as np

THETA = np.arange(48) * np.pi / 24
cs, sn = np.cos(THETA), np.sin(THETA)
RULE = "paired inner and outer transitions along a visible dish arc"


def _axis(q):
    _, _, a, b, t = q[:, :5].T[:, :, None]
    dx, dy = a * cs, b * sn
    return np.stack(
        [dx * np.cos(t) - dy * np.sin(t), dy * np.cos(t) + dx * np.sin(t)], axis=-1
    )


def _propose(rgb):
    h, w = rgb.shape[:2]
    # Weighted luminance minus red-blue contrast tends to separate a
    # pale ceramic lip from its warm neighbors. It is only a proposal.
    grade = cv.addWeighted(rgb[:, :, 2], 0.7, rgb[:, :, 0], -0.3, 78)
    if (
        cv.countNonZero(cv.compare(grade, 120, cv.CMP_GE)) < 0.017 * h * w
        or cv.countNonZero(
            cv.compare(cv.subtract(rgb[:, :, 0], rgb[:, :, 2]), 42, cv.CMP_GE)
        )
        < 0.036 * h * w
    ):
        return
    curves = []
    sm = cv.GaussianBlur(grade, (3, 3), 0.65)
    edge = cv.Canny(sm, 21, 46)
    # Fit overlapping pieces of each arc so a frame edge or utensils
    # breaking the perimeter need not become part of the ellipse.
    for c in cv.findContours(edge, cv.RETR_LIST, cv.CHAIN_APPROX_NONE)[0]:
        if len(c) < 40:
            continue
        for n in dict.fromkeys((len(c), 48, 82)):
            if n > 280 or (n != len(c) and len(c) < 1.25 * n):
                continue
            for j in range(0, len(c) - n + 1, n // 2):
                q = c[j : j + n]
                _, _, b, r = cv.boundingRect(q)
                if b < 16 or r < 9:
                    continue
                (x, y), (d, l), angle = cv.fitEllipse(q)
                if (
                    l < 21
                    or l > w * 1.24
                    or d / l < 0.48
                    or not 0 < x < w
                    or not 0 < y < h
                ):
                    continue
                f = (angle - 90) * np.pi / 180
                if d / l < 0.83 and abs(f) > 0.62:
                    continue
                curves.append([x, y, l / 2, d / 2, f])
    if not curves:
        return
    q = np.array(curves)
    uv = _axis(q)[:, ::3]
    scales = np.array([0.3, 0.5, 0.82, 0.9, 1.12])
    sites = q[:, None, None, :2] + uv[:, None] * scales[None, :, None, None]
    vis = ((sites[:, 3] >= 0) & (sites[:, 3] < [w, h])).all(2)
    z = (
        cv.remap(
            grade,
            sites.reshape(-1, 16, 2).astype("f"),
            None,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        .reshape(len(q), -1, 16)
        .astype("f")
    )
    crest = z[:, 2:4].max(1)
    support = (
        (crest > 101) & (crest - z[:, 0:2].mean(1) > 22) & (crest - z[:, 4] > 12) & vis
    ).sum(1)
    q = q[(support >= 5) & (support >= vis.sum(1) * 0.45)]
    if not len(q):
        return
    return q


def _measure(gray, rgb, q):
    h, w = gray.shape
    uv = _axis(q)
    scales = np.arange(4, 53, dtype="f") / 40
    sites = (q[:, None, None, :2] + uv[:, None] * scales[None, :, None, None]).astype(
        "f"
    )

    def sample(a):
        return (
            cv.remap(
                a,
                sites.reshape(len(q), -1, 2),
                None,
                cv.INTER_LINEAR,
                borderMode=cv.BORDER_REPLICATE,
            )
            .reshape(len(q), 49, 48, *a.shape[2:])
            .astype("f")
        )

    z = sample(rgb)
    g = sample(gray)
    support = ((sites[:, 38] >= 0) & (sites[:, 38] < [w, h])).all(2)

    def avg(u):
        return (u * support).sum(1) / np.maximum(support.sum(1), 1)

    heat = np.ptp(z, axis=3)
    pale = z.mean(3) - heat
    center = pale[:, :20:2].mean(1)
    crest = pale[:, 28:36:2].max(1)
    edge = crest - pale[:, 38:46:2].min(1)
    inside = crest - center
    texture = np.abs(np.diff(g[:, :20:2], axis=2)).mean((1, 2))
    warm = heat[:, :20:2]
    arc = avg((crest > 114) & (edge > 26) & (inside > 34))
    # Confirm an independent luminance change on both sides of the rim.
    deriv = g[:, 4:] - g[:, :-4]
    down = -deriv[:, 31:39].min(1)
    up = deriv[:, 19:32].max(1)
    strong = (down > 21) & (crest > 116) & (up > 6)
    dual = avg(strong)
    visible = support.mean(1)
    valid = (
        (visible > 0.31)
        & (arc > 0.71)
        & (avg(crest > 125) > 0.72)
        & (avg(edge > 20) > 0.77)
        & (avg(crest) > 130)
        & (avg(edge) > 68)
        & (avg(inside) > 110)
        & (texture > 7)
        & (warm.mean((1, 2)) > 46)
        & (warm.std((1, 2)) > 13)
        & (avg(pale[:, 32] - pale[:, 38] > 26) > 0.57)
        & (dual > 0.78)
        & (avg(-deriv[:, 32:37].min(1) > 24) > 0.73)
    )

    score = arc + dual + visible * 0.45 + avg(edge) / 350
    for j in np.argsort(-score):
        if not valid[j]:
            continue
        # The first transition into the crest estimates the inside boundary.
        first = np.argmax(pale[j, 16:36] >= crest[j, None] - 38, axis=0)
        valid_rays = strong[j] & support[j]
        width = 1 - np.median((first[valid_rays] + 20) / 40)
        yield (
            q[j],
            float(score[j]),
            valid_rays,
            float(np.clip(width, 0.08, 0.33)),
            float(dual[j]),
            float(visible[j]),
        )


def _parts(q, valid, width, size):
    x, y, a, b, t = q

    def project(theta, s):
        dx, dy = a * np.cos(theta) * s, b * np.sin(theta) * s
        result = np.column_stack(
            [
                dx * np.cos(t) - dy * np.sin(t) + x + 0.5,
                dy * np.cos(t) + dx * np.sin(t) + y + 0.5,
            ]
        )
        return result / size

    # Keep a single supported arc rather than painting through the opening.
    # The longest uninterrupted run is capped at half the rim to fit the
    # twelve coordinates allowed for each independently editable contour.
    runs = np.stack([np.roll(valid, -j) for j in range(24)], axis=1)
    lengths = np.cumprod(runs, axis=1).sum(1)
    start = lengths.argmax()
    length = lengths[start]
    if length < 7:
        return
    angles = np.linspace(start, start + length - 1, 6) * np.pi / 24
    outer = project(angles, 1.0)
    inner = project(angles[::-1], 1 - width)
    # Clip the dish to the frame, preserving intersections instead of
    # projecting every invisible point onto the nearest frame corner.
    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], "f")
    _, border = cv.intersectConvexConvex(project(THETA[::4], 1.0).astype("f"), unit)
    if border is None or len(border) < 3:
        return
    body = border.reshape(-1, 2).astype(float)
    while len(body) > 12:
        # Remove the least consequential corner of the clipped polygon.
        a = np.roll(body, 1, axis=0) - body
        b = np.roll(body, -1, axis=0) - body
        loss = abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
        body = np.delete(body, loss.argmin(), axis=0)
    return [
        ("dish", np.clip(body, 0, 1)),
        ("dish_rim", np.clip(np.vstack([outer, inner]), 0, 1)),
    ]


def detect(gray, image=None):
    if image is None or min(gray.shape) < 24:
        return []
    # The arc length windows and thresholds are calibrated at 160 pixels.
    if max(gray.shape) > 160:
        scale = 160 / max(gray.shape)
        gray = cv.resize(
            gray,
            tuple(max(1, round(n * scale)) for n in gray.shape[::-1]),
            interpolation=cv.INTER_AREA,
        )
        if min(gray.shape) < 24:
            return []
    size = gray.shape[::-1]
    rgb = (
        cv.resize(image, size, interpolation=cv.INTER_AREA)
        if image.shape[:2] != gray.shape
        else image
    )
    q = _propose(rgb)
    if q is None:
        return []
    result = []
    keep = []
    for anchor, score, valid, width, dual, visible in _measure(gray, rgb, q):
        if any(
            np.linalg.norm(anchor[:2] - p[:2]) < 0.8 * (anchor[2] + p[2]) for p in keep
        ):
            continue
        parts = _parts(anchor, valid, width, size)
        if not parts:
            continue
        keep.append(anchor)
        result.append(
            (
                score,
                parts,
                RULE,
                {
                    "method": "color contour and grayscale edge pairs",
                    "rim_fraction": round(width, 3),
                    "dual_edge_fraction": round(dual, 3),
                    "visible_fraction": round(visible, 3),
                },
            )
        )
    return result
