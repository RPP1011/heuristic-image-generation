"""Find separate foreground shapes against surrounding bands of similar structure."""

import json
from functools import lru_cache

import cv2 as cv
import numpy as np

from . import radial_shape
from .bezel_shape import context
from .profile_shape import HERE, candidates, tables
from .terrain_shape import evaluate, unpack


def masks(g):
    """Propose both polarities and link fragments of the same outer contour."""
    smooth = cv.GaussianBlur(g, (5, 5), 0.93)
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
    for t in range(26, 238, 18):
        for test in (smooth < t, smooth > t):
            mask = test.astype("u1")
            yield mask
            yield cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel)
    for lo in (28, 68, 132):
        border = cv.Canny(smooth, lo, lo * 2)
        for n in (3, 5):
            yield cv.morphologyEx(border, cv.MORPH_CLOSE, np.ones((n, n), "u1"))
    # Estimate structure on either side of an interruption at several spans.
    for width in [9, 20, 37]:
        z = cv.blur(smooth, (5, 3)).astype("f")
        left = np.roll(z, width, axis=1)
        right = np.roll(z, -width, axis=1)
        diff = np.minimum(abs(left - z), abs(right - z)) - 0.3 * abs(left - right)
        diff[:, :width] = 0
        diff[:, -width:] = 0
        for t in (21, 50):
            yield cv.morphologyEx((diff > t).astype("u1"), cv.MORPH_CLOSE, kernel)


def proposed(g):
    found = []
    seen = set()
    h, w = g.shape
    for mask in masks(g):
        for path in cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]:
            x, y, a, b = cv.boundingRect(path)
            if b < 19 or a < 8 or a * b > h * w * 0.64 or not 0.14 < a / b < 2.3:
                continue
            if x <= 0 or y <= 0 or x + a >= w or y + b >= h:
                continue
            area = cv.contourArea(path)
            ratio = area / (a * b)
            if not 0.16 < ratio < 0.84:
                continue
            key = (x // 3, y // 3, a // 4, b // 4, round(ratio * 7))
            if key in seen:
                continue
            seen.add(key)
            found.append((x, y, a, b, ratio, path))
    return found


def describe(g, objects):
    """Shape statistics in a coordinate system tied to the measured support."""
    boxes = np.array([o[:5] for o in objects])
    x, y, w, h, ratio = boxes.T
    mask = []
    outlines = []
    for i, (l, t, a, b, z, path) in enumerate(objects):
        im = np.zeros((b, a), "u1")
        cv.drawContours(im, [path], -1, 255, -1, offset=(-l, -t))
        mask.append(cv.resize(im, (12, 16), interpolation=cv.INTER_AREA))
        eps = max(0.62, 0.012 * (a + b))
        q = cv.approxPolyDP(path, eps, True)
        while len(q) > 12:
            eps *= 1.21
            q = cv.approxPolyDP(path, eps, True)
        outlines.append(q[:, 0] + 0.5)
    m = np.stack(mask).astype("f") / 255
    xx, yy = np.meshgrid(
        (np.arange(24) + 0.5) / 12 - 0.5, (np.arange(24) + 0.5) / 16 - 0.25
    )
    mx = (x[:, None, None] + xx * w[:, None, None] - 0.5).astype("f")
    my = (y[:, None, None] + yy * h[:, None, None] - 0.5).astype("f")
    a = (
        cv.remap(
            g,
            mx.reshape(-1, 24),
            my.reshape(-1, 24),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )
        .reshape(-1, 24, 24)
        .astype("f")
    )
    dx = abs(a[:, :, 2:] - a[:, :, :-2])
    dy = abs(a[:, 2:] - a[:, :-2])
    features = [
        w / h,
        ratio,
        h / len(g),
        w / g.shape[1],
        x / g.shape[1],
        y / len(g),
        (y + h) / len(g),
        (x + 0.5 * w) / g.shape[1],
        np.minimum(x, g.shape[1] - x - w) / w,
        np.minimum(y, len(g) - y - h) / h,
    ]
    for z in [m, m.transpose(0, 2, 1)]:
        u = z.mean(2)
        center = (z * np.linspace(-1, 1, z.shape[2])).sum(2) / (z.sum(2) + 0.1)
        gap = abs(np.diff(z, axis=2)).sum(2)
        left = (z > 0.38).argmax(2)
        right = (z[:, :, ::-1] > 0.38).argmax(2)
        spread = 1 - (left + right) / z.shape[2]
        for t in (u, abs(center), gap, spread, spread - u):
            features.extend([t.mean(1), t.std(1), t.min(1), t.max(1)])
            if z.shape[1] == 16:
                features.extend(t.reshape(len(m), 8, -1).mean(2).T)
            else:
                features.extend((t[:, :6] + t[:, ::-1][:, :6]).T)
    for upper, lower in [
        (0, 4),
        (4, 8),
        (8, 13),
        (13, 17),
        (17, 20),
        (20, 22),
        (4, 20),
    ]:
        inner = a[:, upper:lower, 7:17]
        lhs = a[:, upper:lower, :5]
        rhs = a[:, upper:lower, 19:]
        outer = np.concatenate([lhs, rhs], axis=2)
        scale = outer.std((1, 2)) + 8
        high = dx[:, upper:lower, 6:16].mean((1, 2))
        vert = dy[:, upper:lower, 6:16].mean((1, 2))
        edge = np.concatenate(
            [dx[:, upper:lower, :5], dx[:, upper:lower, -5:]], axis=2
        ).mean((1, 2))
        cross = np.concatenate(
            [dy[:, upper:lower, :5], dy[:, upper:lower, -5:]], axis=2
        ).mean((1, 2))
        features.extend(
            [
                inner.std((1, 2)),
                scale,
                outer.std(2).mean(1),
                abs(lhs.mean(2) - rhs.mean(2)).mean(1),
                high,
                vert,
                edge,
                cross,
                high / (edge + 2),
                vert / (cross + 2),
                high / (vert + 2),
                edge / (cross + 2),
                abs(inner.mean((1, 2)) - outer.mean((1, 2))) / scale,
                inner.std((1, 2)) / scale,
            ]
        )
    return outlines, np.column_stack(features).astype("f").astype(float)


def samples(g):
    rows = proposed(g)
    if not rows:
        return [], []
    return describe(g, rows)


def simplify(path):
    """Prioritize area fidelity when simplifying a jointed contour to twelve corners."""
    a, b, w, h = cv.boundingRect(path)
    # Retain the largest bend at each scale before optimizing agreement with the outline.
    local = path - np.array([a, b], "i")
    mask = np.zeros((h, w), "u1")
    cv.drawContours(mask, [local], -1, 1, -1)
    fraction = float(mask.mean())
    area = int(mask.sum())
    test = np.zeros_like(mask)

    def fit(q):
        test.fill(0)
        cv.fillPoly(test, [q], 1)
        overlap = int((mask & test).sum())
        return overlap / (area + int(test.sum()) - overlap)

    eps = 0.45
    q = cv.approxPolyDP(local, eps, True)[:, 0]
    while len(q) > 26:
        eps *= 1.3
        q = cv.approxPolyDP(local, eps, True)[:, 0]
    while len(q) > 12:
        candidates = [np.delete(q, j, axis=0) for j in range(len(q))]
        q = max(candidates, key=fit)
    return q + [a + 0.5, b + 0.5], fit(q), fraction


def overlap(a, b):
    low = np.maximum(a.min(0), b.min(0))
    high = np.minimum(a.max(0), b.max(0))
    inter = np.maximum(0, high - low).prod()
    return inter / max(1.0, np.ptp(a, axis=0).prod() + np.ptp(b, axis=0).prod() - inter)


def select(g, model, ctx):
    context = {k: float(evaluate(ctx, z["context"])) for k, z in model.items()}
    roles = [k for k in model if context[k] > 1.15]
    if not roles:
        return []
    objects = proposed(g)
    if not objects:
        return []
    qs, xs = describe(g, objects)
    candidates = []
    for role in roles:
        score = evaluate(xs, model[role]["local"])
        c = context[role]
        total = score + 0.8 * c
        for j in np.argsort(-total)[:7]:
            if total[j] < 4.6 or score[j] < 1.7:
                break
            _, _, w, h, _, path = objects[j]
            if role == "sports" and not 0.14 < w / h < 1.05:
                continue
            if role != "sports" and not 0.57 < w / h < 2.26:
                continue
            if any(r[0] == role and overlap(r[-1], qs[j]) > 0.38 for r in candidates):
                continue
            q, fit, fill = simplify(path)
            if len(q) < 4 or fit < 0.76:
                continue
            candidates.append((role, float(score[j]), c, fit, fill, q))
    return candidates


def border_context(g, q):
    """Look beyond a candidate silhouette for continuations and open space."""
    (l, t), (r, b) = q.min(0), q.max(0)
    h = b - t
    w = r - l
    u = (np.arange(44) - 21.5) / 22
    v = (np.arange(72) - 35.5) / 40
    a = cv.remap(
        g,
        np.broadcast_to((l + r) * 0.5 + u * max(0.44 * h, w), (72, 44)).astype("f"),
        np.broadcast_to((t + b) * 0.5 + v[:, None] * h, (72, 44)).astype("f"),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    ).astype("f")
    a = cv.GaussianBlur(a, (3, 3), 0.65)
    dy, dx = np.gradient(a)
    ax, ay = abs(dx), abs(dy)
    mag = ax + ay
    z = np.array(q)
    j = np.array([22, 0.0]) + np.array(
        [-(l + r) * 0.5 * 22 / max(0.44 * h, w), 16 - t * 40 / h]
    )
    pts = np.rint(z * [22 / max(0.44 * h, w), 40 / h] + j).astype("i")
    m = cv.fillPoly(np.zeros((72, 44), "u1"), [pts], 1).astype("f")
    outer = cv.dilate(m, np.ones((7, 7), "u1")) - m
    inner = cv.erode(m, np.ones((3, 3), "u1"))
    rim = m - inner
    out = [w / h, h, m.sum() / 40]
    for band in [
        slice(3, 15),
        slice(15, 23),
        slice(23, 37),
        slice(37, 46),
        slice(46, 56),
        slice(56, 69),
        slice(15, 56),
    ]:
        for v in (ax, ay):
            values = v[band]
            mid = values[:, 14:30]
            sides = np.hstack([values[:, :11], values[:, 33:]])
            out.extend(
                [
                    mid.mean(),
                    mid.std(),
                    sides.mean(),
                    sides.std(),
                    mid.mean() / (sides.mean() + 1),
                    mid.mean(0).max(),
                    np.max(mid, 1).mean(),
                    (mid > 12).mean(),
                ]
            )
        for mask in (inner, rim, outer):
            weights = mask[band]
            out.extend(
                [
                    (channel[band] * weights).sum() / (1 + weights.sum())
                    for channel in (ax, ay, mag > 8)
                ]
            )
        signal = mag[band]
        out.extend(
            [
                signal.mean(0).std(),
                signal.mean(1).std(),
                signal.mean(1).min(),
                signal.mean(1).max(),
            ]
        )
    for plane in (m, ax, ay):
        sums = plane.reshape(18, 4, 44).mean(1)
        out.extend(sums[:, 14:30].mean(1))
        out.extend(sums.max(1))
    return np.asarray(out, "f").astype(float)


def crown(g, q):
    """Probe above the measured contour. A strong peak may also be an arm."""
    (l, t), (r, b) = q.min(0), q.max(0)
    h = b - t
    w = r - l
    j = round(max(0, l - 0.60 * h))
    k = round(max(0, t - 1.55 * h))
    box = g[k : round(b + 0.30 * h), j : round(r + 0.60 * h)]
    # enlarge small subjects, reducing gradient aliasing
    scale = min(2.45, max(1.0, 43 / h))
    crop = cv.resize(box, None, fx=scale, fy=scale)
    a, z = tables()
    pp = candidates(
        crop,
        z + 0.35 * a,
        minimum=1.75,
        limit=36,
        scales=[
            round(i * h * scale, 3)
            for i in [0.098, 0.124, 0.155, 0.196, 0.248, 0.31, 0.39]
            if i * h * scale >= 4
        ],
    )
    found = []
    for score, x, y, d, _ in pp:
        x = x / scale + j
        y = y / scale + k
        d = d / scale
        extend = (t - y) / h
        if not -0.38 < extend < 1.2:
            continue
        if not 0.091 < d / (b - y) < 0.40:
            continue
        dist = cv.pointPolygonTest(q.astype("f"), (x, y), True)
        xu = min(r, max(l, x))
        if abs(xu - x) > 0.25 * h or (dist < -0.32 * h and extend < 0.10):
            continue
        if extend > 0.10 and abs(x - (l + r) / 2) > 0.55 * w + 0.1 * h:
            continue
        fit = (
            score
            - abs(np.log(6.25 * d / (b - y))) * 0.63
            - max(-dist / h - extend, 0) * 1.8
        )
        found.append((fit, x, y, d, extend, score))
    return max(found, default=(0, 0, 0, 0, 0, 0))


def extend(g, q, h):
    """Trace two continuous side edges from the head peak to the measured contour."""
    z, x, y, d, e, _ = h
    t, b = q[:, 1].min(), q[:, 1].max()
    if e < 0.14 or z < 3.20 or min(x, g.shape[1] - x) < 2:
        return
    old = cv.fillPoly(np.zeros_like(g), [q.astype("i")], 1)
    mask = old.copy()
    leg = np.where(mask[int(t) : int(t + 0.65 * d) + 1])[1]
    cx = (leg.min() + leg.max()) * 0.5
    width = max(0.51 * d, min(1.16 * d, (leg.max() - leg.min()) * 0.5))
    start = max(0, round(y - d * 0.6))
    stop = min(len(g), int(t + 0.42 * d) + 1)
    yy = np.arange(start, stop)
    delta = (yy - y) / d
    rows = np.clip((yy - y) / (t - y), 0, 1)
    pos = x + (cx - x) * rows
    radius = d * np.interp(
        delta,
        [-0.6, -0.4, 0.25, 0.43, 0.82, 1.05],
        [0.18, 0.48, 0.51, 0.46, 1.04, 1.11],
    )
    mix = np.clip((yy - t + 0.39 * d) / d * 1.3, 0, 1)
    radius = radius * (1 - mix) + width * mix
    dx = cv.Sobel(cv.GaussianBlur(g, (3, 3), 0.72), cv.CV_32F, 1, 0, ksize=1)
    edges = []
    for sign in [-1, 1]:
        u = np.arange(g.shape[1])
        xx = (u[None, :] - pos[:, None]) * sign
        rule = abs(xx - radius[:, None]) / d
        votes = np.clip(abs(dx[yy]) / 32, 0, 1.35) - rule * 1.6
        votes[(xx <= 1) | (xx > 1.8 * d)] = -1e3
        memo = []
        cost = abs(u[:, None] - u[None, :])
        mat = 0.25 * cost + np.maximum(cost - 3, 0)
        for j in range(1, len(yy)):
            scores = votes[j - 1, :, None] - mat
            votes[j] += scores.max(0)
            memo.append(scores.argmax(0))
        path = [votes[-1].argmax()]
        for row in memo[::-1]:
            path.append(row[path[-1]])
        edges.append(path[::-1])
    for a, u, v in zip(yy, *edges, strict=True):
        mask[a, u : v + 1] = 1
    path = max(
        cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0],
        key=cv.contourArea,
    )
    outline, fit, _ = simplify(path)
    if (
        fit >= 0.76
        and len(outline) >= 4
        and outline[:, 1].min() < t
        and outline[:, 1].max() >= b - 0.15 * (b - t)
    ):
        return outline


BODY_RULE = "jointed silhouette and independently supported head or upper contour"
FOOD_RULE = "projected rim with a textured interior and consistent sectors"


@lru_cache(maxsize=1)
def parameters():
    data = json.loads((HERE / "cluster_votes.json").read_bytes())
    people = {
        role: {kind: unpack(params) for kind, params in values.items()}
        for role, values in data["people"].items()
    }
    return (
        people,
        unpack(data["check"]),
        unpack(data["rim"]["context"]),
        unpack(data["rim"]["local"]),
        unpack(data["dish"]),
        unpack(data["texture"]),
    )


def person(g, local, scene, fit, fill, q, check):
    edge = float(evaluate(border_context(g, q), check))
    score = local + 0.25 * scene + 0.35 * edge + 2 * (fill - 0.42) + 3 * (fit - 0.85)
    if edge < 0.5 or score < 4.9:
        return
    peak = crown(g, q)
    if peak[0] < 2.75:
        return
    if peak[4] >= 0.14:
        if edge < 1 or score < 5.3:
            return
        q = extend(g, q, peak)
        if q is None:
            return
    return "person", q / g.shape[::-1], float(score), float(scene)


def pizza(g, rgb, scene, meal, texture):
    if scene <= 0.6 or not meal:
        return
    params, local, dish = max(meal, key=lambda r: r[1] + 0.2 * r[2])
    score = local + 0.8 * scene + 0.2 * dish
    x, y, r, k, t = params
    if r < 30 or score < 5 or local < 2:
        return
    arc = radial_shape.check(g, params)
    if arc < 0.15 or score + 2 * arc < 7:
        return
    if (arc < 0.8 or score < 6) and evaluate(
        radial_shape.structure(rgb, params), texture
    ) < 0.5:
        return
    a = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    u = np.cos(a)
    q = np.stack([x + r * u, y + r * (t * u + k * np.sin(a))], 1)
    return "pizza", np.clip((q + 0.5) / g.shape[::-1], 0, 1), float(score), float(scene)


def decide(g, rgb, body, scene, meal):
    _, check, _, _, _, texture = parameters()
    found = []
    for role, *params in body:
        if role == "sports":
            item = person(g, *params, check)
            if item is not None:
                found.append(item)
    item = pizza(g, rgb, scene, meal, texture)
    if item is not None:
        found.append(item)
    return sorted(found, key=lambda t: -t[2])


def detect(g, rgb):
    """Find independent silhouettes. A scene vote alone never creates an object."""
    people, _, room, local, dish, _ = parameters()
    c = context(g)
    body = select(g, people, c)
    scene = float(evaluate(c, room))
    meal = []
    if scene > 0.6:
        qs, xs = radial_shape.describe(g, radial_shape.broad(g))
        meal = list(zip(qs, evaluate(xs, local), evaluate(xs, dish), strict=True))
        if rgb.shape[:2] != g.shape:
            rgb = cv.resize(
                rgb,
                g.shape[::-1],
                interpolation=cv.INTER_AREA if len(g) <= len(rgb) else cv.INTER_LINEAR,
            )
    return decide(g, rgb, body, scene, meal)


def conflicts(a, b):
    low = np.maximum(a.min(0), b.min(0))
    high = np.minimum(a.max(0), b.max(0))
    area = np.maximum(0, high - low).prod()
    return area > 0.25 * min(np.ptp(a, axis=0).prod(), np.ptp(b, axis=0).prod())


def insert(rows, size, found, *, trace=False):
    """Leave already assigned foreground individuals and their parts intact."""
    from .object_shapes import FORMS

    protected = {
        "person",
        "person_head",
        "traffic_light",
        "dog",
        "horse",
        "bird",
        "cat",
        "sheep",
        "animal",
        "zebra",
        "cow",
        "giraffe",
        "elephant",
        "pizza",
        "bowl",
        "clock",
        "sports_ball",
        "tv",
        "laptop",
        "car",
        "bus",
        "truck",
        "bicycle",
        "motorcycle",
        "chair",
        "stop_sign",
        "cup",
        "bottle",
    }
    added = []
    for role, q, score, scene in found:
        if len(rows) + len(added) >= 96:
            break
        poly = q * size
        if any(
            part.get("role") in protected and conflicts(poly, np.asarray(outline))
            for part, outline, _ in rows + added
        ):
            continue
        rule = BODY_RULE if role == "person" else FOOD_RULE
        info = {
            "method": "RGB rules",
            "inferred_role": role,
            "rule": rule,
            "fit": round(score, 5),
            "context": round(scene, 5),
            "uncertain": True,
        }
        part = {"form": FORMS.get(role, "clay"), "role": role}
        added.append((part, poly, info if trace else rule))
    return rows + added if added else rows
