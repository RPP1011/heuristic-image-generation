"""Check neighboring cabin hypotheses across views before deciding on a car."""

import cv2 as cv
import numpy as np

from . import lineup_shape as line
from . import motorcar_shape as car


def context(g):
    """Use the existing structural street evidence for joint hypothesis ranking."""
    return float(
        line.evaluate(line.context(g).astype("f").astype(float), line.parameters()[0])
    )


def _one(g):
    weights, local, contact = car.parameters()
    raw = np.asarray(car.scan(car.levels(g), weights, limit=16), dtype="f")
    if not len(raw):
        return np.empty((0, 12))
    q = car.boxes(raw)
    k = raw[:, 4].astype(int)
    z = (raw[:, 0] - np.array([3.47, 5.30])[k]) / np.array([0.26, 0.35])[k]
    features = car.describe(g, q)
    score = np.array(car.evaluate(features, local))
    base = np.array(car.evaluate(car.compact(g, q), contact))
    # car.describe starts with the complete lineup feature table. Each
    # threshold path indexes the same columns even with the extra fields.
    side = np.array(line.judge(features, line.parameters()[2]))
    use = (
        (q[:, 2] < g.shape[1] * 0.65)
        & (q[:, 1] > 0.19 * len(g))
        & (q[:, 1] < 0.94 * len(g))
    )
    band = features[:, line.describe(g, q[:1]).shape[1] :]
    return np.column_stack(
        [q, k, z, score, base, side, band[:, 1], band[:, 3], band[:, 7]]
    )[use]


def _both(g):
    a = _one(g)
    b = _one(cv.flip(g, 1))
    b[:, 0] = g.shape[1] - b[:, 0]
    return np.vstack(
        [np.column_stack([a, np.zeros(len(a))]), np.column_stack([b, np.ones(len(b))])]
    )


def _road(g, raw):
    p = line.samples(g, raw[:, :4])
    center = p[:, :, 9:29]
    floor = center[:, 33:].mean((1, 2))
    strip = center[:, 23:31].mean(2)
    low = strip.min(1)
    contact = center[:, 29:37] - center[:, 24:32]
    turn = contact.mean(2) - 0.25 * contact.std(2)
    loc = turn.argmax(1)
    rise = turn.max(1)
    shoulder = center[:, 15:23].mean(2).max(1)
    lower = np.minimum(shoulder, floor) - low
    blank = p[:, 33:, 6:32].std((1, 2))
    # A base touching the road must end on both sides too.
    sides = p[:, 23:31]
    outside = np.stack([sides[:, :, :5], sides[:, :, 33:]], 1).mean(3).min(2)
    border = outside.min(1) - low
    hood = center[:, 15:21, 5:15].mean(2).max(1)
    glass = center[:, 8:15, 5:15].mean(2).min(1)
    # A wider pylon continuing across the shape is poor evidence for a small car.
    q = center[:, 9:24]
    symmetry = np.abs(q[:, :, 0:10] - q[:, :, -1:-11:-1]).mean((1, 2)) / (
        q.std((1, 2)) + 9
    )
    return np.column_stack([lower, rise, blank, border, hood - glass, symmetry, loc])


def _rank(g, raw, scene):
    if not len(raw):
        return []
    x, y, w, h, k, z, score, base, side, ground, edge, _busy, mirror = raw.T
    lower, rise, blank, border, glass, sym, _loc = _road(g, raw).T
    ok = (
        (w < 0.38 * g.shape[1])
        & (h < 0.25 * len(g))
        & (y > 0.28 * len(g))
        & (y < 0.9 * len(g))
        & (lower > 7)
        & (rise > 6)
    )
    q = z + 0.58 * score + 0.25 * base + 0.32 * side
    q += 0.5 * np.clip(ground / 5, 0, 1) + 0.3 * np.clip(edge / 4, 0, 1)
    q += (
        0.5 * np.clip((lower + rise) / (blank + 14) / 3, 0, 1.5)
        + 0.55 * np.clip(border / 40, -1, 1)
        + 0.25 * np.clip(glass / 50, 0, 1)
    )
    q += 0.8 * (0.7 - sym)
    x0, y0 = x - w * 0.5, y - h * 0.5
    x1, y1 = x + w * 0.5, y + h * 0.5

    def intersect(l, r):
        return np.maximum(0, np.minimum(r[:, None], r) - np.maximum(l[:, None], l))

    a = intersect(x0, x1) * intersect(y0, y1)
    iou = a / (w * h + (w * h)[:, None] - a)
    both = (iou > 0.36) & (mirror[:, None] != mirror) & ok
    quality = np.where(both, q + 0.75 * iou, -1e3)
    j = quality.argmax(1)
    ii = np.arange(len(q))
    support = quality[ii, j]
    paired = support > -5
    s = np.where(paired, 0.68 * q + 0.32 * (support - 0.45), q - 0.76) + 0.45 * min(
        scene, 2
    )
    out = []
    taken = set()
    for i in np.argsort(-s):
        if s[i] < 0.9:
            break
        if i in taken or not ok[i]:
            continue
        r = j[i] if paired[i] else i
        box = raw[i, :4] * 0.68 + raw[r, :4] * 0.32
        taken.update(np.flatnonzero((iou[i] > 0.26) | (iou[r] > 0.3)))
        out.append((float(s[i]), box, int(k[i]), float(iou[i, r]), i, r))
    return out


def _soft(g, q):
    x, y, w, h = q.T[:, :, None]
    # Borrow the same neighborhood grid from the existing cabin detector.
    u, v, s = np.array(
        [
            (0, 0, 1),
            (0, 0, 0.83),
            (0, 0, 1.17),
            (-0.09, 0, 1),
            (0.09, 0, 1),
            (0, 0.09, 1),
            (0, -0.09, 1),
        ]
    ).T
    boxes = np.stack([x + w * u, y + h * v, w * s, h * s], axis=2).reshape(-1, 4)
    f = car.describe(g, boxes)
    m = np.asarray(car.evaluate(f, car.parameters()[1])).reshape(-1, len(s))
    n = np.asarray(line.judge(f, line.parameters()[2])).reshape(-1, len(s))
    stamp = np.asarray(
        car.evaluate(car.compact(g, boxes), car.parameters()[2])
    ).reshape(-1, len(s))
    votes = m * 0.6 + n * 0.5 + stamp * 0.25
    weights = np.exp(np.clip(votes, -3, 3))
    out = (weights[:, :, None] * boxes.reshape(-1, len(s), 4)).sum(1) / weights.sum(1)[
        :, None
    ]
    return out, np.column_stack([m.mean(1), n.mean(1), stamp.mean(1), votes.std(1)])


def insert(rows, size, offers, *, trace=False):
    from .scene_checks import extend

    allowed = [item for item in offers if not line.occupied(rows, item[1][0][1] * size)]
    return extend(rows, size, allowed, trace=trace, foreground=True)


def _surface(g, image, q):
    """Check that the axle shadow returns to a relatively smooth surface."""
    x, y, w, h = q
    u, v = np.meshgrid(np.linspace(-0.8, 0.8, 17), np.linspace(-0.8, 1.1, 20))
    img = (
        image
        if image is not None and image.shape[:2] == g.shape
        else cv.cvtColor(g, cv.COLOR_GRAY2RGB)
    )
    p = cv.remap(
        img,
        (x + u * w - 0.5).astype("f"),
        (y + v * h - 0.5).astype("f"),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    ).astype("f")
    t = p.mean(2)
    base = t[10:14, 4:13].mean(1).min()
    above = t[7:11, 4:13].mean(1).max()
    floor = t[14:19, 3:14]
    texture = abs(np.diff(floor, axis=0)).mean() + abs(np.diff(floor, axis=1)).mean()
    saturation = np.ptp(p[14:19, 3:14], axis=2).mean()
    return (
        base < 110
        and min(above, floor.mean()) - base > 24
        and texture < 42
        and saturation < 44
    )


def decide(g, raw, scene, image=None, *, cutoff=4.0):
    if scene < 0.75:
        return []
    items = _rank(g, raw, scene)
    if not items:
        return []
    height, width = g.shape
    anchors, stability = _soft(g, np.array([item[1] for item in items]))
    candidates = []
    for (s, _, kind, agree, j, r), q, (body, flank, tire, _) in zip(
        items, anchors, stability
    ):
        x, y, w, h = q
        if (
            w > 0.30 * width
            or h > 0.19 * height
            or y > 0.84 * height
            or y < 0.32 * height
        ):
            continue
        quality = s + 0.38 * body + 0.24 * flank + 0.16 * tire + 0.25 * min(scene, 2.5)
        quality -= 2 * max(0, w / width - 0.15) + max(0, y / height - 0.73) * 3.5
        quality -= 0.42 * kind + 0.22 * (j == r)
        candidates.append((quality, q, kind))
    result = []
    for strength, q, kind in candidates:
        x, y, w, h = q
        nearby = [
            v
            for v, (a, b, c, d), _ in candidates
            if abs(b - y) < 0.62 * max(d, h)
            and 0.52 < c / w < 2
            and abs(a - x) > w * 0.72
        ]
        if nearby:
            strength += 0.45 * min(2, max(nearby))
        if strength < cutoff or not _surface(g, image, q):
            continue
        shell = line.outline("car_side" if kind else "car", q)
        poly = np.clip(shell / [width, height], 0, 1)
        result.append(
            (
                float(strength),
                [("car", poly)],
                "compact cabin and bounded shadow with neighboring road support",
                {"neighbors": len(nearby)},
            )
        )
    return result


def detect(gray, image=None):
    if min(gray.shape) < 32:
        return []
    scene = context(gray)
    if scene < 0.75:
        return []
    return decide(gray, _both(gray), scene, image)
