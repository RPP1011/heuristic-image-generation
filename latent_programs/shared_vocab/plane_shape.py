"""Estimate broad room planes from the layout of edges and their continuations."""

import json
from functools import lru_cache

import cv2 as cv
import numpy as np

from . import terrain_shape
from .bezel_shape import context
from .profile_shape import HERE

SIDE = 12
ROLES = ("wall", "floor", "ceiling")


def segments(g):
    """Rasterize long edges by direction. Retain the sign of receding diagonals."""
    h, w = g.shape
    layers = np.zeros((6, h, w), "f")
    lines = cv.createLineSegmentDetector(cv.LSD_REFINE_STD).detect(g)[0]
    if lines is not None:
        for a, b in lines.reshape(-1, 2, 2):
            dx, dy = b - a
            length = np.hypot(dx, dy)
            if length < 0.06 * min(h, w):
                continue
            if abs(dx) < 0.25 * abs(dy):
                k = 0
            elif abs(dy) < 0.25 * abs(dx):
                k = 1
            elif dx * dy > 0:
                k = 2
            else:
                k = 3
            p, q = np.rint([a, b]).astype("i")
            cv.line(layers[k], p, q, float(min(1, length / (0.28 * max(h, w)))))
            cv.line(layers[4 if k < 2 else 5], p, q, float(length / max(h, w)))
    return layers


def field(g):
    """Local texture, sustained lines and relative orientation at several scales."""
    a = g.astype("f")

    def pool(z):
        return cv.resize(z, (SIDE, SIDE), interpolation=cv.INTER_AREA)

    def power(z):
        return np.sqrt(cv.blur(z * z, (7, 7)))

    dx = cv.Sobel(a, -1, 1, 0) / 8
    dy = cv.Sobel(a, -1, 0, 1) / 8
    xx, yy = abs(dx), abs(dy)
    mag = cv.magnitude(dx, dy)
    fine = abs(a - cv.blur(a, (3, 3)))
    wide = abs(a - cv.blur(a, (11, 11)))
    corner = np.minimum(xx, yy)
    contrast = cv.dilate(a, np.ones((5, 5), "u1")) - cv.erode(a, np.ones((5, 5), "u1"))
    it = [
        mag,
        xx,
        yy,
        corner,
        fine,
        wide,
        contrast,
        mag > 4,
        mag > 18,
        (xx > 2 * yy) & (xx > 4),
        (yy > 2 * xx) & (yy > 4),
        power(mag),
    ]
    for z, span in [(dx, (1, 9)), (dy, (9, 1))]:
        it.extend(
            [
                abs(cv.blur(z, span)),
                abs(cv.blur(z, span)) / (2 + cv.blur(abs(z), span)),
                cv.morphologyEx(abs(z), cv.MORPH_OPEN, np.ones(span[::-1], "u1")),
            ]
        )
    lines = segments(g)
    it.extend(lines)
    q = np.stack([pool(z.astype("f")) for z in it], 2)
    base = q[:, :, 0]
    side = np.sign((SIDE - 1) / 2 - np.arange(SIDE))
    u, v = q[:, :, 20].copy(), q[:, :, 21].copy()
    q[:, :, 20] = np.where(side > 0, u, v)
    q[:, :, 21] = np.where(side > 0, v, u)
    q = np.dstack(
        [
            q,
            q[:, :, 1] / (2 + q[:, :, 2]),
            q[:, :, 0] / (1 + q[:, :, 11]),
            q[:, :, 4] / (2 + q[:, :, 5]),
            q[:, :, 3] / (1 + base),
            q[:, :, 18] + q[:, :, 19],
            q[:, :, 20] + q[:, :, 21],
        ]
    )
    return q.astype("f")


def features(g):
    """Measure transitions from each cell towards the frame and the other side."""
    q = field(g)
    y, x = np.mgrid[:SIDE, :SIDE]
    near = np.minimum(x, SIDE - 1 - x)
    out = [q, near[..., None], y[..., None]]
    # Compare a patch to its neighborhood and to the quietest places in its row.
    sel = q[
        :, :, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 16, 18, 19, 20, 21, 22, 23, 28, 29]
    ]
    for span in [(3, 3), (7, 1), (1, 7)]:
        out.append(cv.blur(sel, span))
    out.append(cv.blur(sel, (5, 5)) - sel)
    for z, axis in [(sel, 0), (sel, 1)]:
        avg = z.mean(axis, keepdims=True)
        low = np.sort(z, axis=axis)
        low = (low[:3] if axis == 0 else low[:, :3]).mean(axis, keepdims=True)
        out.extend([np.broadcast_to(a, z.shape) for a in (avg, low)])
    upper = sel.cumsum(0) / (y + 1)[..., None]
    lower = sel[::-1].cumsum(0)[::-1] / (SIDE - y)[..., None]
    left = sel.cumsum(1) / (x + 1)[..., None]
    right = sel[:, ::-1].cumsum(1)[:, ::-1] / (SIDE - x)[..., None]
    outer = np.where((x < SIDE / 2)[..., None], left, right)
    out.extend([upper, lower, upper - lower, outer, upper - sel, lower - sel])
    # At a floor the rows above often end in several feet or upright supports.
    for j in (-2, 2):
        adj = sel[np.clip(y + j, 0, SIDE - 1), x]
        out.append(cv.blur(adj, (3, 1)) - cv.blur(sel, (3, 1)))
    return np.concatenate(out, 2).reshape(SIDE * SIDE, -1).astype("f")


def room(g, ctx=None):
    """Pool long axes and where they terminate within the scene."""
    q = field(g)
    u = q.reshape(4, 3, 4, 3, -1).mean((1, 3))
    sides = np.concatenate([u[:, :2], u[:, ::-1][:, :2]], axis=1)
    if ctx is None:
        ctx = context(g)
    return (
        np.r_[
            ctx,
            (sides[:, :2] + sides[:, 2:]).ravel(),
            abs(sides[:, :2] - sides[:, 2:]).ravel(),
            q.mean((0, 1)),
            q.std((0, 1)),
        ]
        .astype("f")
        .astype(float)
    )


def scores(gray, local):
    """Evaluate the same structural tests on each cell of the scene."""
    from .near_shape import evaluate

    x = features(gray)
    return {
        k: np.array(evaluate(x, model), "f").reshape(SIDE, SIDE)
        for k, model in local.items()
    }


def components(gray, unary):
    """Approximate connected regions with a bounded editable contour."""
    h, w = gray.shape
    dense = cv.resize(unary, (w, h), interpolation=cv.INTER_LINEAR)
    selection = (dense > 0).astype("u1")
    size = max(1, round(min(h, w) * 0.017))
    selection = cv.morphologyEx(
        selection, cv.MORPH_CLOSE, np.ones((2 * size + 1, 2 * size + 1), "u1")
    )
    _n, labels, stats, _ = cv.connectedComponentsWithStats(selection)
    for i in np.argsort(-stats[1:, 4]) + 1:
        _x, _y, b, a, area = stats[i]
        if area < 0.043 * gray.size:
            break
        if b < 0.12 * w or a < 0.105 * h:
            continue
        mask = labels == i
        path = max(
            cv.findContours(
                mask.astype("u1"), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
            )[0],
            key=cv.contourArea,
        )
        epsilon = 0.013 * max(h, w)
        poly = cv.approxPolyDP(path, epsilon, True)[:, 0]
        while len(poly) > 12:
            epsilon *= 1.24
            poly = cv.approxPolyDP(path, epsilon, True)[:, 0]
        if len(poly) < 3 or cv.contourArea(poly) < 0.68 * area:
            continue
        q = (poly + 0.5) / [w, h]
        q[q < 0.025] = 0
        q[q > 0.975] = 1
        yield q, float(dense[mask].mean()), float(area / gray.size)


@lru_cache(maxsize=1)
def parameters():
    rules = json.loads((HERE / "plane_votes.json").read_bytes())
    return {k: terrain_shape.unpack(v) for k, v in rules["scene"].items()}, rules[
        "regions"
    ]


def eligible(v):
    """Require scene agreement before searching for any individual outline."""
    r = v["room"]
    if r >= 1.25 and v["w"] >= 1.45:
        yield "w"
    if r > 0 and v["f"] >= 0.5:
        yield "f"
    if r > 0.25 and v["c"] >= 1.5:
        yield "c"


def select(gray, scene, maps):
    found = []
    for k in eligible(scene):
        z = maps[k]
        peak = float(z.max())
        if k == "w":
            if peak < 1.7:
                continue
            limit = 0.4
        elif k == "c":
            if peak < 0.6 or (peak < 1.25 and scene[k] < 3):
                continue
            limit = -0.55
        else:
            if peak < 1.7 and (peak < 1.3 or scene[k] < 1.75):
                continue
            limit = 0.0
        for poly, score, area in components(gray, z - limit):
            score += limit
            value = (scene["room"] + scene[k]) * 0.5 + score * 0.65 + area
            width, depth = np.ptp(poly, axis=0)
            if k == "w":
                if area < 0.085 or depth < 0.26 or value < 3.0:
                    continue
            elif k == "f":
                if (
                    area < 0.085
                    or poly[:, 1].max() < 0.95
                    or width < 0.32
                    or value < 1.15
                ):
                    continue
                if area < 0.12 and value < 2.2:
                    continue
                if (
                    scene["room"] < 1.15
                    and width < 0.8
                    and scene[k] < 2.0
                    and score < 0.94
                ):
                    continue
            else:
                if (
                    area < 0.06
                    or poly[:, 1].min() > 0.04
                    or width < 0.44
                    or value < 1.85
                ):
                    continue
            role = ROLES["wfc".index(k)]
            found.append(
                (
                    role,
                    poly,
                    {
                        "scene": round(scene["room"], 5),
                        "surface": round(scene[k], 5),
                        "local": round(score, 5),
                    },
                )
            )
            break
    return found


def detect(gray):
    if min(gray.shape) < 32 or np.ptp(gray) < 25:
        return []
    scene, local = parameters()
    x = room(gray)
    v = {k: float(terrain_shape.evaluate(x, model)) for k, model in scene.items()}
    chosen = {k: local[k] for k in eligible(v)}
    if not chosen:
        return []
    return select(gray, v, scores(gray, chosen))


RULE = "connected room surface supported by directional edges, their ends and local texture"


def footprint(poly):
    mask = np.zeros((64, 64), "u1")
    cv.fillPoly(mask, [np.rint(np.asarray(poly) * 63).astype("i")], 1)
    return mask


def insert(rows, size, found, *, trace=False):
    """Prepend room geometry without changing the identity of existing parents."""
    if not found or len(rows) >= 96:
        return rows
    roles = {p.get("role") for p, _, _ in rows}
    if roles.intersection(
        {"sky", "road", "water", "ground", "traffic_light", "stop_sign"}
    ):
        return rows
    prior = np.zeros((64, 64), "u1")
    for part, q, _ in rows:
        if part.get("role") and part["role"] not in ROLES:
            m = footprint(np.asarray(q).reshape(-1, 2) / size)
            # A close-up of a handheld object has the same parallel edges as
            # a room, but the scale does not support interpreting them as walls.
            if m.mean() > 0.14 and part["role"] in {
                "cell_phone",
                "remote",
                "mouse",
                "fork",
                "knife",
                "spoon",
                "toothbrush",
            }:
                return rows
            prior |= m
    planes = []
    for role, poly, votes in found:
        if role in roles:
            continue
        m = footprint(poly)
        if (m & prior).sum() > 0.42 * m.sum():
            continue
        part = {"form": "wood" if role == "floor" else "plaster", "role": role}
        detail = {
            "method": "RGB rules",
            "rule": RULE,
            "inferred_role": role,
            "uncertain": True,
            **votes,
        }
        planes.append((part, poly * size, detail if trace else RULE))
        roles.add(role)
        if len(rows) + len(planes) >= 96:
            break
    if not planes:
        return rows
    return planes + [
        (
            {**part, "parent": part["parent"] + len(planes)}
            if "parent" in part
            else part,
            q,
            t,
        )
        for part, q, t in rows
    ]
