"""Look for objects with a repeating spatial arrangement of edges."""

import json
from functools import lru_cache

import cv2 as cv
import numpy as np

from . import setting_shape
from .bezel_shape import context
from .near_shape import evaluate as judge
from .profile_shape import HERE, field
from .terrain_shape import evaluate, unpack

SCALES = (10, 12, 15, 18, 22, 27, 33, 40, 49, 60, 73, 89, 109, 133)
CELLS = 7
SIDE = 9


def grids(gray):
    """Sample shared orientation cells once for every candidate type."""
    for d in SCALES:
        if d > 1.12 * max(gray.shape):
            break
        s = 2 * CELLS / d
        if min(gray.shape) * s < 5:
            break
        f = field(
            cv.resize(
                gray,
                None,
                fx=s,
                fy=s,
                interpolation=cv.INTER_AREA if s < 1 else cv.INTER_LINEAR,
            )
        )
        # Centers are two cells or more from each frame edge.
        pad = SIDE // 2 - 2
        q = cv.copyMakeBorder(f, pad, pad, pad, pad, cv.BORDER_CONSTANT)
        if min(q.shape[:2]) < SIDE:
            continue
        yield d, q


def peaks(gray, weights, *, limit=12, patches=False):
    """Return local maxima with corresponding centers in pixel-edge coordinates."""
    rows = [[] for _ in weights]
    for d, q in grids(gray):
        pitch = d / CELLS
        h, w = q.shape[0] - SIDE + 1, q.shape[1] - SIDE + 1
        a = np.lib.stride_tricks.sliding_window_view(
            q, (SIDE, SIDE), axis=(0, 1)
        ).transpose(0, 1, 3, 4, 2)
        scores = (a.reshape(h * w, -1) @ weights.T).reshape(h, w, -1)
        best = cv.dilate(scores, np.ones((3, 3), "u1")).reshape(scores.shape)
        for k, vs in enumerate(rows):
            u = scores[:, :, k]
            yy, xx = np.where(u == best[:, :, k])
            for j in np.argsort(-u[yy, xx])[: min(limit, 5)]:
                y, x = yy[j], xx[j]
                vs.append(
                    (
                        float(u[y, x]),
                        float((x + 2.25) * pitch),
                        float((y + 2.25) * pitch),
                        d,
                        a[y, x].copy() if patches else None,
                    )
                )
    out = []
    for vs in rows:
        keep = []
        for v in sorted(vs, key=lambda r: -r[0]):
            _, x, y, d, _ = v
            if any(
                (x - i) ** 2 + (y - j) ** 2 < (0.29 * max(d, s)) ** 2
                and min(d, s) > 0.55 * max(d, s)
                for _, i, j, s, _ in keep
            ):
                continue
            keep.append(v)
            if len(keep) >= limit:
                break
        out.append(keep)
    return out


def samples(g, boxes):
    """Resample a narrow border on every side in the candidate's own coordinates."""
    x, y, w, h = np.asarray(boxes, dtype=float).T[:, :, None, None]
    axis = (np.arange(38) - 18.5) / 24
    mx = np.broadcast_to(x + w * axis - 0.5, (len(boxes), 38, 38)).astype("f")
    my = np.broadcast_to(y + h * axis[:, None] - 0.5, (len(boxes), 38, 38)).astype("f")
    z = cv.remap(
        g,
        mx.reshape(-1, 38),
        my.reshape(-1, 38),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    )
    # Keep the blur within each patch. Stacking unpadded patches vertically
    # would make the first and last rows depend on the neighboring candidate.
    padded = np.pad(z.reshape(-1, 38, 38), ((0, 0), (1, 1), (0, 0)), mode="reflect")
    blurred = cv.GaussianBlur(padded.reshape(-1, 38).astype("f"), (3, 3), 0.77)
    return blurred.reshape(-1, 40, 38)[:, 1:-1]


def describe(g, boxes):
    """Compare paired flanks, crossbars, internal changes and continuation outside."""
    z = samples(g, boxes)
    dy = z[:, 2:, 1:-1] - z[:, :-2, 1:-1]
    dx = z[:, 1:-1, 2:] - z[:, 1:-1, :-2]
    a = z[:, 1:-1, 1:-1]
    x, y, w, h = np.asarray(boxes, dtype=float).T
    f = [y / len(g), w, h, np.minimum(x, g.shape[1] - x) / w]
    for upright in [True, False]:
        # A row profile and a column profile use the same vocabulary of tests.
        e, c, t = (
            (dx, dy, a)
            if upright
            else (dy.transpose(0, 2, 1), dx.transpose(0, 2, 1), a.transpose(0, 2, 1))
        )
        for start, end in [
            (0, 5),
            (5, 11),
            (11, 18),
            (18, 24),
            (24, 30),
            (31, 36),
            (6, 30),
        ]:
            band = e[:, start:end]
            left = band[:, :, :13]
            right = -band[:, :, -13:][:, :, ::-1]
            flank = np.stack([left, right], axis=1)
            across = flank.mean(2)
            env = abs(across).max(2)
            mid = abs(band[:, :, 13:23]).mean((1, 2))
            edge = abs(flank[:, :, :, 3:9]).mean((2, 3))
            energy = abs(band).mean((1, 2))
            inner = t[:, start:end, 11:25]
            bg = np.concatenate([t[:, start:end, :4], t[:, start:end, -4:]], axis=2)
            diff = inner.mean((1, 2)) - bg.mean((1, 2))
            cross = c[:, start:end, 9:27]
            peak = np.minimum(across.max(2).min(1), 255)
            drop = np.minimum((-across).max(2).min(1), 255)
            f.extend(
                [
                    mid,
                    energy,
                    mid / (energy + 3),
                    edge.min(1),
                    edge.mean(1) / (mid + 3),
                    env.max(1),
                    env.min(1),
                    env.min(1) / (energy + 3),
                    peak,
                    drop,
                    np.maximum(peak, drop) / (energy + 3),
                    abs(across.mean(1)).max(1),
                    inner.std((1, 2)),
                    bg.std((1, 2)),
                    diff,
                    abs(diff) / (bg.std((1, 2)) + 7),
                    inner.mean(2).std(1),
                    inner.mean(1).std(1),
                    inner.max((1, 2)) - inner.min((1, 2)),
                    abs(cross).mean((1, 2)),
                    abs(cross.mean(2)).max(1),
                    cross.mean(2).max(1),
                    cross.mean(2).min(1),
                ]
            )
            if upright:
                # Signed agreement of a pair of flanks at similar offsets.
                f.extend(
                    [
                        np.minimum(left, -right).mean(1).max(1),
                        np.minimum(left, right).mean(1).max(1),
                        abs(left - right).mean((1, 2)) / (energy + 3),
                        abs(inner[:, :, :7] - inner[:, :, ::-1][:, :, :7]).mean((1, 2))
                        / (inner.std((1, 2)) + 5),
                    ]
                )
            else:
                f.extend([edge[:, 0], edge[:, 1], env[:, 0] / (env[:, 1] + 4)])
        # Long uninterrupted straight lines weaken a local transition.
        for start, end in [(0, 36), (5, 31), (10, 26)]:
            vals = e[:, start:end]
            coherence = abs(vals.mean(1)) / (abs(vals).mean(1) + 4)
            f.extend(
                [
                    coherence.max(1),
                    coherence.mean(1),
                    coherence[:, 4:10].max(1),
                    coherence[:, -10:-4].max(1),
                ]
            )
    return np.column_stack(f).astype("f")


RATIOS = {
    "chair": 0.76,
    "chair_back": 1.14,
    "bottle": 0.355,
    "cup": 0.76,
    "car": 1.28,
    "car_side": 1.95,
}


def extent(name, x, y, d):
    ratio = RATIOS[name]
    return x, y, d * min(1, ratio), d * min(1, 1 / ratio)


def frame(box):
    x, y, w, h = box
    return np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2])


@lru_cache(maxsize=1)
def parameters():
    data = json.loads((HERE / "lineup_votes.json").read_bytes())
    weights = np.array([data["templates"][k] for k in ("car", "car_side")], "f") / 1e5
    return (
        unpack(data["scene"]),
        weights,
        data["local"],
        tuple(map(unpack, data["settings"])),
    )


def search(g, weights, model):
    candidates = []
    for (name, center, scale), group in zip(
        [("car", 4.83, 0.215), ("car_side", 7.02, 0.28)], peaks(g, weights), strict=True
    ):
        for s, x, y, d, _ in group:
            candidates.append((name, x, y, d, (s - center) / scale))
    if not candidates:
        return []
    vals = judge(describe(g, [extent(*v[:4]) for v in candidates]), model)
    return [(*r, v) for r, v in zip(candidates, vals, strict=True)]


def nearby(g, k, x, y, d, model):
    """Recheck offsets and scales, including support under the body."""
    height = d / (1.36 if k == "car" else 2.12)
    offsets = np.array(
        [
            (u, v, s)
            for s in (0.87, 1.0, 1.15)
            for u, v in (
                (0.0, 0.0),
                (-0.09, 0.0),
                (0.09, 0.0),
                (0.0, -0.085),
                (0.0, 0.085),
            )
        ]
    )
    boxes = offsets[:, [0, 1, 2, 2]] * [d, d / RATIOS[k], d, height] + [x, y, 0, 0]
    votes = np.array(judge(describe(g, boxes), model))
    z = samples(g, boxes)
    profile = z[:, :, 10:28].mean(2)
    low = profile[:, 22:32].min(1)
    road = profile[:, 32:].mean(1)
    busy = z[:, 32:, 8:30].std((1, 2))
    contrast = np.minimum(road - low, profile[:, 13:22].max(1) - low) / (busy + 20.0)
    w = np.exp((votes + 0.3 * np.minimum(contrast, 2)).clip(-6, 3))
    w /= w.sum()
    return w @ boxes, float(votes.mean()), float(votes.max()), float(w @ contrast)


def outline(k, box):
    """Keep a narrow cabin above the low, wider body."""
    u, v, w, h = box
    shape = np.array(
        [
            [-0.5, 0.30],
            [-0.46, -0.14],
            [-0.32, -0.44],
            [-0.2, -0.5],
            [0.24, -0.5],
            [0.37, -0.39],
            [0.48, -0.10],
            [0.50, 0.31],
            [0.44, 0.49],
            [-0.43, 0.49],
        ]
    )
    if k == "car_side":
        shape = np.array(
            [
                [-0.5, 0.28],
                [-0.48, -0.04],
                [-0.32, -0.20],
                [-0.20, -0.45],
                [0.19, -0.45],
                [0.35, -0.18],
                [0.48, -0.06],
                [0.5, 0.31],
                [0.40, 0.48],
                [-0.41, 0.48],
            ]
        )
    return shape * [w, h] + [u, v]


def vehicles(g, scene, weights, local):
    h, w = g.shape
    other = cv.flip(g, 1)
    left = search(g, weights, local)
    right = search(other, weights, local)
    accepted = []
    for flipped, im, active, opposite in [
        (False, g, left, right),
        (True, other, right, left),
    ]:
        for k, x, y, d, z, v in active:
            if d > w * 0.28 or not 0.29 * h < y < 0.92 * h or z + v < 0.2 or v < -0.5:
                continue
            pair = max(
                (
                    a + b
                    for _, u, t, e, a, b in opposite
                    if min(d, e) >= 0.67 * max(d, e)
                    and np.hypot(x + u - w, y - t) <= 0.33 * d
                ),
                default=-5.0,
            )
            if pair < 0.45:
                continue
            box, avg, high, contact = nearby(im, k, x, y, d, local)
            if contact < 1 or avg < -0.25:
                continue
            quality = (
                0.65 * v
                + 0.85 * z
                + 0.5 * min(scene, 2)
                + 0.4 * avg
                + 0.35 * high
                + 0.42 * min(contact, 2.5)
                + 0.7 * pair
            )
            if quality < 3.75:
                continue
            q = outline(k, box)
            if flipped:
                q[:, 0] = w - q[:, 0]
            # A second strong horizontal boundary just below the apparent
            # wheels often means the patch lies on a larger vehicle.
            u, v = (q.min(0) + q.max(0)) * 0.5
            a, b = np.ptp(q, axis=0)
            if v + 0.85 * b > h:
                continue
            road = samples(g, [(u, v + 0.75 * b, a, 1.75 * b)])[0, 16:31, 7:31]
            if road.std(0).mean() > 23:
                continue
            accepted.append(
                (
                    quality,
                    q,
                    {
                        "fit": round(quality, 5),
                        "opposite": round(pair, 5),
                        "contact": round(contact, 5),
                        "view": k,
                    },
                )
            )
    for _, q, details in sorted(accepted, key=lambda v: -v[0]):
        yield "car", np.clip(q / [w, h], 0, 1), details


def detect(gray):
    if min(gray.shape) < 32 or np.ptp(gray) < 25:
        return []
    room, weights, local, params = parameters()
    ctx = context(gray).astype("f").astype(float)
    scene = float(evaluate(ctx, room))
    result = []
    if scene >= 0.9:
        result.extend(vehicles(gray, scene, weights, local))
    table = setting_shape.detect(gray, ctx, params)
    if table is not None:
        result.append(("dining_table", *table))
    return result


RULES = {
    "car": "compact cabin and road contact confirmed in both orientations",
    "dining_table": "far edge supporting separate settings with raised rim evidence",
}


def occupied(rows, polygon):
    """Avoid duplicate cars and claims on parts of other vehicles."""
    lo, hi = polygon.min(0), polygon.max(0)
    for part, q, _ in rows:
        if part.get("role") not in {
            "car",
            "bus",
            "truck",
            "train",
            "motorcycle",
            "boat",
            "airplane",
        }:
            continue
        q = np.asarray(q)
        a, b = q.min(0), q.max(0)
        intersection = np.maximum(0, np.minimum(hi, b) - np.maximum(lo, a)).prod()
        if intersection > 0.4 * min((hi - lo).prod(), (b - a).prod()):
            return True
    return False


def insert(rows, size, found, *, trace=False):
    """Put the table beneath the foreground and keep every parent link valid."""
    from .object_shapes import FORMS

    result = rows
    for role, polygon, info in found:
        if len(result) >= 96:
            break
        q = polygon * size
        piece = {"form": FORMS[role], "role": role}
        rule = RULES[role]
        details = (
            {
                "method": "RGB rules",
                "inferred_role": role,
                "uncertain": True,
                "rule": rule,
                **info,
            }
            if trace
            else rule
        )
        entry = (piece, q, details)
        if role == "dining_table":
            if any(
                p.get("role") in {"dining_table", "bed", "road", "water", "ground"}
                for p, _, _ in result
            ):
                continue
            result = [
                entry,
                *[
                    (
                        {**p, "parent": p["parent"] + 1} if "parent" in p else p,
                        outline,
                        t,
                    )
                    for p, outline, t in result
                ],
            ]
        elif not occupied(result, q):
            result = [*result, entry]
    return result
