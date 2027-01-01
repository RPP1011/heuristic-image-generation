"""Extend a partial person only along the observed edges below the waist."""

from functools import lru_cache
from itertools import product

import cv2
import numpy as np

from . import distant_shape, outline_shape
from .figures import edge_scores, fields
from .object_shapes import FINE_OUTLINE_RULE, FORMS, layer, reindex

LEG_RULE = "opposed shin edges continuing from a common hip line"


def group_support(rows, size, head):
    """Compare the new head with previously accepted, independently located heads."""
    x, y = (head.min(0) + head.max(0)) / 2
    width = np.ptp(head[:, 0])
    if width <= 0:
        return False
    for part, q, _ in rows:
        if part.get("role") != "person_head":
            continue
        q = np.asarray(q) / size
        u, v = (q.min(0) + q.max(0)) / 2
        if (
            0.65 * width <= np.ptp(q[:, 0]) <= 1.5 * width
            and 1.25 * width < abs(x - u) < 12 * width
            and abs(y - v) * size[1] < 3 * width * size[0]
        ):
            return True
    return False


def distant(items, scan):
    """Share the existing fine scan. A cluster cannot bootstrap its own support."""
    gray, _, peaks = scan
    proposals = []
    for score, parts, info in outline_shape.propose(gray, peaks):
        head = parts[1][1]
        bottom = 1 - (head[:, 1].max() + head[:, 1].min()) / 2
        diameter = np.ptp(head[:, 0]) * gray.shape[1] / 1.02
        cut = bottom * len(gray) < 4.35 * diameter
        group = group_support(items.rows, items.size, head)
        if score >= 3.6 or cut or group:
            proposals.append(
                (score, parts, dict(info, group_support=group, frame_cut=bool(cut)))
            )
    return distant_shape.append(items, proposals, rule=FINE_OUTLINE_RULE)


def redundant(items):
    """Remove small unheaded outlines almost wholly inside larger people."""
    people = {i for i, (p, _, _) in enumerate(items.rows) if p.get("role") == "person"}
    headed = {
        p.get("parent") for p, _, _ in items.rows if p.get("role") == "person_head"
    } & people
    if not headed or not (people - headed):
        return set()
    factor = 256 / max(items.size)
    size = tuple(np.ceil(items.size[::-1] * factor).astype(int) + 1)
    masks = {i: np.zeros(size, "u1") for i in people}
    for j, (p, q, _) in enumerate(items.rows):
        owner = p.get("parent", j)
        if owner in masks:
            cv2.fillPoly(
                masks[owner], [np.rint(np.asarray(q) * factor).astype("i4")], 1
            )
    rejected = set()
    for j in people - headed:
        m = masks[j]
        area = m.sum()
        overlap = [masks[i] for i in headed if (masks[i] & m).sum() > 0.12 * area]
        if overlap:
            union = np.maximum.reduce(overlap)
            if area < 0.35 * union.sum() and (union & m).sum() > 0.85 * area:
                rejected.add(j)
    return rejected


@lru_cache(None)
def variations():
    return np.array(
        list(
            product(
                [0.66, 0.81, 0.96, 1.1, 1.25],
                [-0.34, -0.17, 0, 0.17, 0.34],
                [-0.36, -0.18, 0, 0.18, 0.36],
                [-0.22, -0.10, 0.02, 0.14],
            )
        )
    ).T


def follow(gray, q, head):
    """Follow a measured pair of flanks to a crossbar or the frame edge."""
    if len(q) != 10:
        return
    x, y = (head.min(0) + head.max(0)) / 2
    d = np.ptp(head[:, 0]) / 1.02
    l, r = q[4:6]
    high = (l[1] + r[1]) / 2
    if abs(l[1] - r[1]) > 0.2 * d or not 2.5 * d < high - y < 4.2 * d:
        return
    if len(gray) < high + 0.46 * d or d < 4.5:
        return
    width = (r[0] - l[0]) * 0.5
    cx = (r[0] + l[0]) * 0.5
    if not 0.55 * d < width < 1.8 * d:
        return
    if abs(cx - x) > 0.85 * d:
        return
    g = fields(gray)
    length = min((len(gray) - 1 - high) / d, 7.3 - (high - y) / d)
    # test horizontal strokes crossing the projected torso and either outside flank
    axis = np.linspace(-1.8, 1.8, 27)
    levels = np.arange(-0.2, length, 0.09)
    xy = np.stack(np.meshgrid(cx + d * axis, high + levels * d), -1)
    vertical = cv2.remap(g, xy.astype("f"), None, cv2.INTER_LINEAR)
    across = -vertical[:, :, 0] + 0.36 * abs(vertical[:, :, 3])
    inside = across[:, 8:19].mean(1)
    outside = np.maximum(across[:, :8].mean(1), across[:, 19:].mean(1))
    barriers = np.minimum(inside, 0.6 * inside + 0.4 * outside)
    stop = np.flatnonzero(barriers > 0.39)
    if len(stop):
        length = min(length, levels[stop[0]])
    if length < 0.42:
        return
    steps = np.linspace(0, length, 19)
    start, shift, drift, taper = variations()
    mid = cx / d + shift[:, None] + drift[:, None] * steps
    rad = start[:, None] + taper[:, None] * steps
    xx = mid[:, None, :] + rad[:, None, :] * np.array([-1, 1])[None, :, None]
    xy = np.stack([xx * d, np.broadcast_to(high + d * steps, xx.shape)], -1)
    normals = (drift[:, None] + np.array([-1, 1])[None, :] * taper[:, None])[:, :, None]
    a, b, c, e, _ = np.moveaxis(
        cv2.remap(
            g, xy.reshape(len(xx), -1, 2).astype("f"), None, cv2.INTER_LINEAR
        ).reshape(*xx.shape, 5),
        -1,
        0,
    )
    direction = (a * (1 - normals**2) - 2 * b * normals) / (1 + normals**2)
    edge = direction + 0.36 * abs(c - e * normals)
    av = edge.mean(-1)
    value = (
        av.mean(1) * 0.55
        + av.min(1) * 0.45
        - 0.13 * abs(shift)
        - 0.16 * abs(start - width / d)
        - 0.1 * abs(drift)
    )
    value[rad[:, -1] < 0.46] = -1
    k = np.argmax(value)
    points = np.vstack((xy[k, 0, (0, -1), :], xy[k, 1, (-1, 0), :]))
    body = np.vstack([q[:4], points, q[6:]])

    if (
        (high - y) / d + length > 6.4
        or value[k] < 0.4
        or min(edge[k, :, :9].mean(1).min(), edge[k, :, 9:].mean(1).min()) < 0.15
    ):
        return
    # A sharp pinch usually means we have latched on to an unrelated
    # vertical below the waist. A widening outline needs continuity of
    # contrast from the old sides to the new ones, as opposed to a saddle.
    span = body[6, 0] - body[5, 0]
    if span < width:
        return
    if span > 2 * width:
        sides = np.stack([body[3:6], body[6:9][::-1]])
        _, signed, _ = edge_scores(gray, sides)
        if signed[:, 0] @ signed[:, 1] <= 0:
            return
    return np.clip(body, 0, gray.shape[1::-1]), {
        "flank_fit": round(float(value[k]), 4),
        "crossbar": bool(len(stop)),
    }


@lru_cache(None)
def strides():
    """Pairs of thigh and shin contours in units of head width."""
    data = []
    for knee, width, spread, drift in product(
        [4.1, 4.8, 5.5, 6.2],
        [0.44, 0.64, 0.84],
        [0.44, 0.74, 1.04, 1.34, 1.64],
        [-0.9, -0.6, -0.3, 0, 0.3, 0.6, 0.9],
    ):
        # vary spread, length and direction of shins
        ankle = knee * 1.49
        pair = []
        for sign in [-1, 1]:
            hip = width + 0.14
            kx = 0.48 + 0.42 * (spread - 0.44)
            pts = np.array(
                [
                    [0.01, knee * 0.7],
                    [kx - 0.5 * width, knee],
                    [spread - 0.34 * width, ankle],
                    [spread + 0.46 * width, ankle],
                    [kx + 0.5 * width, knee],
                    [hip, knee * 0.7],
                ]
            )
            pts[:, 0] *= sign
            pts[:, 0] += drift * (pts[:, 1] / ankle - 0.45) * 1.8
            pair.append(pts)
        data.append(pair)
    return np.array(data)


def pair_for(gray, q, head):
    """Check inner and outer edges and stop at evidence for both feet."""
    x, y = (head.min(0) + head.max(0)) / 2
    d = np.ptp(head[:, 0]) / 1.02
    if d < 4.5 or len(gray) < y + 6.1 * d or len(q) != 10:
        return
    cx = q[4:6, 0].mean()
    if abs(cx - x) > 0.85 * d:
        return
    paths = strides() * d + [cx, y]
    valid = (
        (paths[:, :, :, 1].max((1, 2)) < len(gray) + 0.2 * d)
        & (paths[:, :, :, 0].min((1, 2)) >= 0)
        & (paths[:, :, :, 0].max((1, 2)) <= gray.shape[1])
    )
    if not valid.any():
        return
    paths = paths[valid]
    power, signed, _ = edge_scores(gray, paths)
    value = power + 0.34 * abs(signed)
    shins = value[:, :, [1, 3]].reshape(len(value), -1)
    calves = shins.mean(1) * 0.65 + shins.min(1) * 0.35
    soles = value[:, :, 2].mean(1)
    knees = value[:, :, [0, 4]].mean((1, 2))
    contrast = (signed[:, :, 1] * signed[:, :, 3]).mean(1)
    score = 0.55 * calves + 0.25 * soles + 0.15 * knees + 0.05 * contrast
    k = score.argmax()
    legs = paths[k].copy()
    for leg in legs:
        leg[[0, -1], 1] = np.minimum(leg[[0, -1], 1], q[4:6, 1].mean() - 0.2 * d)

    # Coherent but very strong opposed edges can persist through the frame
    # boundary. Otherwise require evidence at the knee and sole as well.
    if calves[k] < 0.15 or shins[k].min() < 0.02 or contrast[k] < 0.015:
        return
    if contrast[k] < 0.15 and (soles[k] < 0.2 or knees[k] < 0.08 or score[k] < 0.21):
        return
    return legs, {
        "stance_fit": round(float(score[k]), 4),
        "opposition": round(float(contrast[k]), 4),
    }


def crosses_head(legs, heads, owner):
    """Do not extend a distant figure through the head of a nearer one."""
    for k, head in heads.items():
        if k == owner:
            continue
        center = tuple(map(float, (head.max(0) + head.min(0)) / 2))
        radius = 0.3 * np.ptp(head[:, 0])
        if any(
            cv2.pointPolygonTest(leg.astype("f"), center, True) > -radius
            for leg in legs
        ):
            return True
    return False


def overlapping_pairs(rows, extended, heads):
    """Resolve depth when two adjacent upper bodies overlap at the waist.

    For heads at similar scale use the lower one as foreground. Keep
    their existing order when either has other parts or different evidence.
    """
    order = list(range(len(rows)))
    for j in sorted(extended):
        k = j + 2
        if k not in extended or order[j] != j:
            continue
        if rows[j][2]["rule"] != rows[k][2]["rule"]:
            continue
        if any(
            [i for i, (part, _, _) in enumerate(rows) if part.get("parent") == n]
            != [n + 1]
            for n in (j, k)
        ):
            continue
        a, b = heads[j], heads[k]
        width = np.ptp(a[:, 0])
        if (
            not 0.8 * width <= np.ptp(b[:, 0]) <= 1.25 * width
            or a[:, 1].mean() <= b[:, 1].mean() + 0.2 * width
        ):
            continue
        left, right = rows[j][1], rows[k][1]
        if (
            min(left[:, 0].max(), right[:, 0].max())
            - max(left[:, 0].min(), right[:, 0].min())
            < 0.4 * width
        ):
            continue
        order[j : k + 2] = [k, k + 1, j, j + 1]
    return reindex(rows, order)


def refine(gray, items, scan=None, *, peaks=None):
    changed = 0 if scan is None else distant(items, scan)
    if peaks is not None:
        from . import fellow_shape, flank_shape

        had_heads = any(p.get("role") == "person_head" for p, _, _ in items.rows)
        changed += flank_shape.reconsider(gray, items, peaks)
        if had_heads:
            changed += fellow_shape.extend(gray, items)
    rejected = redundant(items)
    if rejected:
        items.rows = layer(items.rows, rejected)
        changed += len(rejected)
    heads = {
        p["parent"]: q
        for p, q, _ in items.rows
        if p.get("role") == "person_head" and "parent" in p
    }
    fitted = {p.get("parent") for p, _, _ in items.rows if p.get("role") == "leg"}
    scale = items.size / gray.shape[1::-1]
    extended_roots = set()
    for j, anchor in heads.items():
        p, q, t = items.rows[j]
        if j in fitted or p.get("role") != "person":
            continue
        body, head = q / scale, anchor / scale
        pair = pair_for(gray, body, head) if len(items.rows) <= 94 else None
        if pair is not None and not crosses_head(pair[0] * scale, heads, j):
            legs, info = pair
            start = len(items.rows)
            for leg in legs:
                items.add(
                    "leg",
                    FORMS["leg"],
                    leg * scale,
                    LEG_RULE,
                    j,
                    uncertain=True,
                    **info,
                )
            if len(items.rows) == start + 2:
                changed += 1
                continue
            del items.rows[start:]
        result = follow(gray, body, head)
        if result is not None:
            extended_roots.add(j)
            extended, info = result
            items.rows[j] = (p, extended * scale, {**t, **info})
            changed += 1
    if len(extended_roots) > 1:
        items.rows = overlapping_pairs(items.rows, extended_roots, heads)
    return changed
