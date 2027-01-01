"""Find separate upright people with compatible scale or local play evidence."""

import json
from functools import lru_cache

import cv2 as cv
import numpy as np

from . import company_shape as co
from . import gait_shape as gs
from . import march_shape as ms
from . import near_shape as ns
from .object_shapes import duplicate_person
from .profile_shape import HERE, field

RULE = "whole upright silhouette with a measured head and nearby support"
W, H, S = 18, 30, 2
span = 22
levels = (14, 17, 20, 24, 29, 35, 42, 51, 62, 74, 90, 110, 132)


@lru_cache(None)
def template():
    model = json.loads((HERE / "stroll_votes.json").read_bytes())
    return np.asarray(model["weights"], "f").reshape(H // 2, W // 2, 8), np.float32(
        model["bias"]
    )


def peaks(image, size):
    """Propose body centers, top edges and heights in the reduced camera frame."""
    if min(size) < 24:
        return np.empty((0, 4))
    weights, bias = template()
    g = cv.cvtColor(image, cv.COLOR_RGB2GRAY)
    cache = []
    for h in levels:
        if h > size[1] * 1.18:
            break
        w0 = int(size[0] * span / h + 0.5)
        h0 = int(size[1] * span / h + 0.5)
        a = cv.resize(
            g,
            (w0, h0),
            interpolation=cv.INTER_AREA if g.shape[0] > h0 else cv.INTER_LINEAR,
        )
        frame = cv.copyMakeBorder(a, 7, 7, 8, 8, cv.BORDER_REPLICATE)
        if frame.shape[0] < H or frame.shape[1] < W:
            continue
        resp = cv.matchTemplate(field(frame), weights, cv.TM_CCORR) + bias
        y, x = np.where(
            (resp >= -0.45) & (resp == cv.dilate(resp, np.ones((5, 3), "u1")))
        )
        if len(x):
            rec = np.column_stack(
                (
                    resp[y, x],
                    (x * S + W * 0.5 - 8) * size[0] / w0,
                    (y * S + (H - span) * 0.5 - 7) * size[1] / h0,
                    np.full(len(x), span * size[1] / h0),
                )
            )
            cache.append(rec)
    if not cache:
        return np.empty((0, 4))
    allrows = np.vstack(cache)
    return allrows[np.argsort(-allrows[:, 0])[:60]]


def feature(g, x, t, h):
    val, (cx, cy, d) = ms.measurements(g, (4.5, x - 0.5, t + h - 0.5, h))
    vote = ms.evaluate(val)
    rail = ms.rails(g, x, t + h, h)
    return np.r_[vote, val[1:8], rail, cx + 0.5, cy + 0.5, d]


def available(shape, rows, size, v):
    chosen = []
    for index, (s, x, t, h) in enumerate(v):
        if (
            s < -0.7
            or t < -0.09 * h
            or x < 0.07 * h
            or x > shape[1] - 0.07 * h
            or t + h > shape[0] + 0.09 * h
        ):
            continue
        if any(
            abs(x - u) < h * 0.20 and abs(t + 0.5 * h - z) < h * 0.32 for u, z in chosen
        ):
            continue
        d = h / 7.1
        part = gs.outline(shape, [s, x, t + 0.64 * d, d], [6.46, 2.32, 0])
        if duplicate_person(rows, part[1][1] * size) or co.covered(rows, size, part):
            continue
        a = v[:, 1]
        m = (
            (abs(a - x) < h * 0.105)
            & (abs(v[:, 2] + v[:, 3] * 0.5 - t - h * 0.5) < h * 0.166)
            & (np.minimum(h, v[:, 3]) > 0.62 * np.maximum(h, v[:, 3]))
        )
        j = np.where(m)[0]
        others = [k for k in j if k != index and v[k, 3] != h]
        support = max([v[k, 0] for k in others] + [-0.8])
        chosen.append((x, t + h * 0.5))
        yield np.array([index, s, x, t, h, support, len(j)])


def proposed(img, shape, rows, size, v, limit=6):
    g = cv.cvtColor(img, cv.COLOR_RGB2GRAY)
    sy, sx = np.array(g.shape) / shape
    tx = []
    from itertools import islice

    for q in islice(available(shape, rows, size, v), limit):
        x, t, h = q[2:5]
        info = feature(g, x * sx, t * sy, h * sy)
        tx.append(np.r_[q, info])
    if not tx:
        return []
    c = np.array(tx)
    xx = c[:, [2, 3, 4]] * [sx, sy, sy]
    z = ns.evaluate(ns.describe(g, xx), ns.parameters())
    return np.column_stack((c, z))


def parts(img, shape, a):
    """Follow the two observed flanks, keeping the head and any split legs attached."""
    g = cv.cvtColor(img, cv.COLOR_RGB2GRAY)
    x, t = a[2:4] * np.array(g.shape[::-1]) / shape[::-1]
    cx, cy, d = a[16:19]
    height = d * 7.1
    q = ms.fit(g, x, t + height, height, cx, cy, d)
    center = np.vstack([poly for _, poly in q]).mean(0)
    return [
        (role, np.clip((center + (poly - center) * [1.10, 1]) / g.shape[::-1], 0, 1))
        for role, poly in q
    ]


def score(a):
    """Combine whole-body and crown scores, discounting rails and misalignment."""
    s, st, vote, head, rel, turn, dx, dy, rail, w = a.T[
        [1, 5, 7, 8, 9, 12, 13, 14, 15, 19]
    ]
    return (
        2 * s
        + st * 0.55
        + 0.55 * vote
        + 0.47 * w
        + 0.60 * head
        + 0.26 * rel
        + 0.29 * turn
        - 0.35 * rail
        - 0.24 * dx
        - 0.28 * dy
    )


def similar(a, b):
    dx = abs(a[2] - b[2])
    h = max(a[4], b[4])
    if dx < 0.21 * min(a[4], b[4]):
        return 10.0
    return 0.85 * abs(np.log(a[4] / b[4])) + abs(a[3] - b[3]) / h + 0.1 * dx / h


def select(a, rows, size, balls):
    """Require local evidence before inspecting a nearby silhouette or ball."""
    if not len(a):
        return []
    z = score(a)

    def anchored(c):
        for n, (part, q, _) in enumerate(rows):
            if part.get("role") != "person":
                continue
            shape = np.vstack([q] + [r for u, r, _ in rows if u.get("parent") == n])
            l, y = shape.min(0)
            w, H = np.ptp(shape, axis=0)
            if H <= 0:
                continue
            cost = similar(c, [0, 0, l + 0.5 * w, y, H])
            if cost < 0.60:
                return True
        return False

    active = []
    for j, c in enumerate(a):
        if z[j] < 2.55 or c[4] > 0.65 * size[1]:
            continue
        near = [k for k, d in enumerate(a) if z[k] > 2.5 and similar(c, d) < 0.65]
        clear = [k for k in near if a[k][9] > -0.25 and a[k][19] > -1.65]
        ball = any(
            0.12 * c[4] < abs(bx - c[2]) < 1.25 * c[4]
            and -0.35 * c[4] < by - c[3] < c[4]
            for bx, by in balls
        )
        if (
            (near and anchored(c))
            or (clear and c[9] > -0.25 and c[19] > -1.65 and z[j] > 2.7)
            or (ball and z[j] > 3.5 and c[1] > 0.5)
        ):
            active.append((float(z[j]), j))
    return sorted(active, reverse=True)


def from_measurements(rgb, shape, rows, size, balls, a):
    # Live and structural encoders can measure earlier rows at different resolutions.
    small = np.asarray(shape[::-1])
    scale = small / size
    converted = [(part, q * scale, trace) for part, q, trace in rows]
    centers = [family[0][1].mean(0) * small for _, family, _, _ in balls]
    found = []
    for confidence, j in select(a, converted, small, centers):
        obs = a[j]
        evidence = {
            "body_vote": round(float(obs[1]), 5),
            "crown_vote": round(float(obs[8]), 5),
            "stance_vote": round(float(obs[7]), 5),
            "relative_vote": round(float(obs[9]), 5),
        }
        found.append((confidence, parts(rgb, shape, obs), evidence))
    return found


def measurements(rgb, shape, rows, size, *, candidates=None):
    """Keep the original proposal set fixed across both grouping tests."""
    if rgb is None or min(shape) < 24:
        return []
    hypotheses = peaks(rgb, shape[::-1])
    if candidates is not None:
        candidates.extend(hypotheses)
    if not len(hypotheses):
        return []
    return proposed(rgb, shape, rows, size, hypotheses)


def detect(rgb, shape, rows, size, balls):
    a = measurements(rgb, shape, rows, size)
    return from_measurements(rgb, shape, rows, size, balls, a)
