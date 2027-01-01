"""Locate individual vehicles across views using signed, oriented edge evidence."""

import json
from functools import lru_cache

import cv2 as cv
import numpy as np

from . import lineup_shape
from .near_shape import evaluate
from .profile_shape import HERE, field

DIAMETERS = (
    13.0,
    16.0,
    20.0,
    25.0,
    31.0,
    38.0,
    47.0,
    58.0,
    72.0,
    89.0,
    110.0,
    136.0,
    168.0,
    208.0,
)
W = 12
H = 10
CELLS = 8
CX = (W - 1) / 2 - 2 + 0.25
CY = (H - 1) / 2 - 2 + 0.25
ASPECTS = (0.72, 0.465)
RULE = "vehicle cabin above road contact"


def frame(image):
    ratio = min(1, 288 / max(image.shape[:2]))
    small = cv.resize(image, None, fx=ratio, fy=ratio, interpolation=cv.INTER_AREA)
    return cv.cvtColor(small, cv.COLOR_RGB2GRAY)


def levels(g):
    for d in DIAMETERS:
        if d > 1.1 * g.shape[1] or d > 2 * len(g):
            break
        step = d / CELLS
        z = cv.resize(
            g,
            None,
            fx=2 / step,
            fy=2 / step,
            interpolation=cv.INTER_LINEAR if step < 2 else cv.INTER_AREA,
        )
        f = cv.copyMakeBorder(field(z), 2, 2, 2, 2, cv.BORDER_CONSTANT)
        if len(f) >= H and f.shape[1] >= W:
            yield d, f


def scan(grids, weights, limit=10, training=False):
    candidates = [[] for _ in weights]
    for d, f in grids:
        step = d / CELLS
        for k, template in enumerate(weights):
            response = cv.matchTemplate(f, template, cv.TM_CCORR)
            best = cv.dilate(response, np.ones((3, 5), "u1"))
            yy, xx = np.where(response == best)
            for idx in np.argsort(-response[yy, xx])[: min(6, limit)]:
                y, x = yy[idx], xx[idx]
                patch = f[y : y + H, x : x + W]
                score = float(response[y, x])
                candidates[k].append(
                    (score, (x + CX) * step, (y + CY) * step, d, patch)
                )
    result = []
    for k, group in enumerate(candidates):
        kept = []
        for score, x, y, d, q in sorted(group, key=lambda v: -v[0]):
            if any(
                abs(x - u) < 0.33 * max(d, w)
                and abs(y - v) < 0.24 * max(d, w)
                and min(d, w) > 0.54 * max(d, w)
                for _, u, v, w, *_ in kept
            ):
                continue
            if training:
                details = [q.copy()]
            else:
                parts = weights[k] * q
                details = [
                    float(z.sum())
                    for z in (
                        parts[:3],
                        parts[3:5],
                        parts[5:7],
                        parts[7:],
                        parts[:, :4],
                        parts[:, 4:8],
                        parts[:, 8:],
                    )
                ]
            kept.append((score, float(x), float(y), d, k, *details))
            if len(kept) == limit:
                break
        result.extend(kept)
    return result


def boxes(raw):
    _, x, y, d, k = np.asarray(raw)[:, :5].T
    return np.column_stack([x, y, d, d * np.asarray(ASPECTS)[k.astype(int)]])


def describe(g, b):
    """Compare the cabin, low body and floor with their continuations."""
    local = lineup_shape.describe(g, b)
    x, y, w, h = np.asarray(b, dtype=float).T[:, :, None, None]
    # Context is wider than the candidate. A dark strip should be bounded by
    # lighter surfaces, and its texture should end near the contact line.
    u, v = np.meshgrid((np.arange(54) - 26.5) / 20, (np.arange(49) - 19) / 20)
    patch = cv.remap(
        g,
        (x + w * u - 0.5).astype("f").reshape(-1, 54),
        (y + h * v - 0.5).astype("f").reshape(-1, 54),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    ).astype("f")
    a = cv.GaussianBlur(patch, (5, 5), 0.87).reshape(-1, 49, 54)
    dx = a[:, 1:-1, 2:] - a[:, 1:-1, :-2]
    dy = a[:, 2:, 1:-1] - a[:, :-2, 1:-1]
    a = a[:, 1:-1, 1:-1]
    center = a[:, :, 18:34]
    band = center.mean(2)
    dark = band[:, 23:32].min(1)
    above = band[:, 14:23].max(1)
    road = band[:, 33:43].mean(1)
    contact = dy[:, 23:33, 18:34].mean(2)
    roof = band[:, 6:13].max(1)
    glass = band[:, 10:18].min(1)
    texture = abs(dx[:, 32:43, 16:36]).mean((1, 2))
    values = [
        (above - dark) / (texture + 8),
        (road - dark) / (texture + 8),
        (np.minimum(above, road) - dark) / (texture + 8),
        contact.max(1) / (texture + 5),
        (np.minimum(roof, above) - glass) / (texture + 8),
        contact.argmax(1),
        abs(band[:, 33:42] - road[:, None]).mean(1),
        texture,
        np.minimum(above, road) - dark,
    ]
    for lo, hi in [(3, 9), (9, 16), (16, 23), (23, 31), (31, 43)]:
        strip = a[:, lo:hi, 16:36]
        center_x = abs(dx[:, lo:hi, 16:36]).mean((1, 2))
        center_y = abs(dy[:, lo:hi, 16:36]).mean((1, 2))
        sides = a[:, lo:hi][:, :, [*range(13), *range(39, 52)]]
        roadline = abs(dy[:, lo:hi].mean(2)).max(1)
        coherence = abs(dy[:, lo:hi, 16:36].mean(2)).max(1)
        values.extend(
            [
                center_x,
                center_y,
                center_x / (center_y + 4),
                center_x / (texture + 5),
                center_y / (texture + 5),
                strip.std(1).mean(1),
                sides.std(1).mean(1),
                sides.std(2).mean(1),
                abs(strip.mean((1, 2)) - sides.mean((1, 2))) / (sides.std((1, 2)) + 6),
                coherence / (roadline + 6),
                coherence / (center_y + 4),
            ]
        )
    return np.column_stack([local, *values]).astype("f")


@lru_cache(maxsize=1)
def parameters():
    data = json.loads((HERE / "motorcar_votes.json").read_bytes())
    return np.array(data["templates"], "f") / 1e5, data["checks"], data["contact"]


def aperture(g, box):
    """Measure the changes across a glass panel below the roof and above the body."""
    x, y, w, h = box
    if min(w, h) < 15 or w / h > 1.75:
        return None
    a = lineup_shape.samples(g, [box])[0]
    # 24 samples across the width and height. Seek an upper and lower
    # transition as well as both diagonal pillars enclosing the glass.
    best = None
    for shift in range(-3, 4):
        mid = 19 + shift
        strip = a[:, mid - 5 : mid + 5]
        profile = strip.mean(1)
        for lo in range(8, 13):
            for hi in range(lo + 3, min(lo + 8, 18)):
                inside = strip[lo:hi]
                top = profile[lo - 2 : lo].mean() - profile[lo:hi].mean()
                bottom = profile[hi : hi + 2].mean() - profile[lo:hi].mean()
                if min(top, bottom) < 14 or inside.std() > 0.9 * min(top, bottom) + 12:
                    continue
                line = a[lo:hi].mean(0)
                left, right = line[mid - 10 : mid - 3], line[mid + 3 : mid + 10][::-1]
                flank = np.array([left[:-2] - left[2:], right[:-2] - right[2:]])
                strength = flank.max(1).min()
                if strength < 9:
                    continue
                l = mid - 9 + flank[0].argmax()
                r = mid + 9 - flank[1].argmax()
                if r - l < 10 or l < 8 or r > 30:
                    continue
                merit = (
                    min(top, bottom)
                    + 0.5 * strength
                    - 0.4 * inside.std()
                    - abs(shift) * 3
                )
                if best is None or merit > best[0]:
                    best = (merit, l, r, lo, hi)
    if best is None or best[0] < 28:
        return None
    _score, l, r, lo, hi = best
    pts = np.array([[l + 1, lo], [r - 1, lo], [r, hi], [l, hi]])
    return (pts - 19) * [w / 24, h / 24] + [x, y]


def perturb(g, box, model):
    """Check whether the body fit persists at nearby positions and scales."""
    x, y, w, h = box
    delta = np.array(
        [
            (u, v, s)
            for s in (0.89, 1, 1.12)
            for u, v in [(0, 0), (-0.065, 0), (0.065, 0), (0, 0.08), (0, -0.08)]
        ]
    )
    alts = delta[:, [0, 1, 2, 2]] * [w, h, w, h] + [x, y, 0, 0]
    scores = np.array(evaluate(describe(g, alts), model))
    weights = np.exp(scores.clip(-6, 4))
    return (
        float(np.median(scores)),
        float(scores.max()),
        (weights @ alts) / weights.sum(),
    )


def compact(g, b):
    x, y, w, h = np.asarray(b).T[:, :, None, None]
    u, v = np.meshgrid((np.arange(24) - 11.5) / 16, (np.arange(24) - 11.5) / 16)
    z = cv.remap(
        g,
        (x - 0.5 + w * u).astype("f").reshape(-1, 24),
        (y - 0.5 + h * v).astype("f").reshape(-1, 24),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    ).astype("f")
    # Reflect each patch independently. The long vertical difference uses
    # the two outermost rows, so a single stacked blur would mix candidates.
    z = np.pad(z.reshape(-1, 24, 24), ((0, 0), (1, 1), (0, 0)), mode="reflect")
    z = cv.GaussianBlur(z.reshape(-1, 24), (3, 3), 0.8).reshape(-1, 26, 24)[:, 1:-1]
    a = z[:, 2:-2, 2:-2]
    dx = z[:, 2:-2, 4:] - z[:, 2:-2, :-4]
    dy = z[:, 4:, 2:-2] - z[:, :-4, 2:-2]
    norm = np.std(a, axis=(1, 2), keepdims=True) + 8
    mean = a.mean((1, 2), keepdims=True)
    values = [(a - mean) / norm, abs(dx) / norm, abs(dy) / norm, dy / norm, dx / norm]
    features = []
    for k, c in enumerate(values):
        part = c.reshape(-1, 10, 2, 10, 2).mean((2, 4))
        opposite = part[:, :, ::-1] * (-1 if k == 4 else 1)
        pair = (part + opposite)[:, :, :5]
        features.extend(
            [pair.reshape(len(b), -1), part.mean(2), abs(part - opposite).mean(2)]
        )
    return np.column_stack(features)


def select(g, small, raw, values):
    """Verify a proposed vehicle across small shifts before emitting any parts."""
    if not len(raw) or max(values) < -0.85:
        return []
    scene = float(
        lineup_shape.evaluate(
            lineup_shape.context(small).astype("f").astype(float),
            lineup_shape.parameters()[0],
        )
    )
    if scene < 0.6:
        return []
    _, model, contact = parameters()
    size = np.array(g.shape[::-1])
    accepted = []
    for s, box, rec in zip(values, boxes(raw), raw, strict=True):
        if s < -0.85 or box[2] > 0.5 * size[0]:
            continue
        med, best, q = perturb(g, box, model)
        norm = q / np.tile(size, 2)
        if med < -0.65 or norm[2] > 0.35:
            continue
        delta = np.array(
            [
                [0, 0, 1],
                [0, -0.08, 0.95],
                [0, 0.08, 1.05],
                [-0.08, 0, 0.94],
                [0.08, 0, 1.06],
            ]
        )
        u = delta[:, [0, 1, 2, 2]] * [q[2], q[3], q[2], q[3]] + [*q[:2], 0, 0]
        base = float(np.mean(evaluate(compact(g, u), contact)))
        kind = int(rec[4])
        # Front/rear and lateral gradient responses have different distributions.
        z = (float(rec[0]) - [3.47, 5.30][kind]) / [0.26, 0.35][kind]
        score = s + med + 0.2 * best + 0.55 * z + 0.8 * base + 0.85 * min(scene, 2)
        if score < 4:
            continue
        poly = lineup_shape.outline("car_side" if kind else "car", norm)
        parts = [("car", np.clip(poly, 0, 1))]
        panel = aperture(g, q)
        if panel is not None and np.all((panel >= 0) & (panel <= size)):
            parts.append(("window_pane", panel / size))
        details = {
            "profile": "side" if kind else "end",
            "body": round(float(s), 4),
            "stability": round(med, 4),
            "contact": round(base, 4),
            "context": round(scene, 4),
            "edges": round(z, 4),
        }
        accepted.append((float(score), parts, details))
    return corroborate(g, sorted(accepted, key=lambda a: -a[0]))


def overlap(poly, mirrored):
    """Best box overlap in the original coordinate system."""
    left, right = poly.min(0), poly.max(0)
    start = mirrored[:, :2] - 0.5 * mirrored[:, 2:]
    end = start + mirrored[:, 2:]
    shared = (np.minimum(right, end) - np.maximum(left, start)).clip(0).prod(1)
    union = (right - left).prod() + mirrored[:, 2:].prod(1) - shared
    return float(np.max(shared / np.maximum(union, 1), initial=0.0))


def corroborate(g, accepted):
    """Require independent support in a reversed scan and around the final outline."""
    if not accepted:
        return []
    weights, model, _ = parameters()
    peaks = scan(levels(cv.flip(g, 1)), weights)
    if not peaks:
        return []
    mirrored = boxes(np.asarray(peaks, dtype="f"))
    mirrored[:, 0] = g.shape[1] - mirrored[:, 0]
    result = []
    for score, parts, details in accepted:
        poly = parts[0][1] * g.shape[::-1]
        agreement = overlap(poly, mirrored)
        if agreement < 0.5:
            continue
        left, right = poly.min(0), poly.max(0)
        x, y = (left + right) / 2
        w, h = right - left
        probes = np.array(
            [
                [x + u * w, y + v * h, w * s, h * s]
                for s in (0.89, 1, 1.12)
                for u, v in ((0, 0), (-0.1, 0), (0.1, 0), (0, 0.1), (0, -0.1))
            ]
        )
        support = float(np.mean(evaluate(describe(g, probes), model)))
        if support <= 0:
            continue
        result.append(
            (
                score,
                parts,
                {
                    **details,
                    "mirror_iou": round(agreement, 4),
                    "outline_support": round(support, 4),
                },
            )
        )
    return result


def detect(image, small=None):
    """RGB only. The optional small frame is the existing scene search reduction."""
    if min(image.shape[:2]) < 12:
        return []
    g = frame(image)
    if min(g.shape) < 10:
        return []
    weights, model, _ = parameters()
    raw = np.asarray(scan(levels(g), weights), dtype="f").reshape(-1, 12)
    if not len(raw):
        return []
    if small is None:
        from .room_rules import search_frame

        small = search_frame(image)
    return select(g, small, raw, evaluate(describe(g, boxes(raw)), model))


def insert(rows, size, found, *, trace=False):
    """Keep the vehicle and measured glass behind prior foreground observations."""
    from .object_shapes import FORMS, reindex

    if not found:
        return rows
    added = []
    for score, parts, details in found:
        base = len(rows) + len(added)
        if base + len(parts) > 96 or lineup_shape.occupied(
            rows + added, parts[0][1] * size
        ):
            continue
        for j, (role, q) in enumerate(parts):
            part = {"form": FORMS[role], "role": role}
            if j:
                part["parent"] = base
            rule = (
                {
                    "method": "RGB rules",
                    "inferred_role": role,
                    "rule": RULE,
                    "fit": round(score, 5),
                    "uncertain": True,
                    **details,
                }
                if trace
                else RULE
            )
            added.append((part, q * size, rule))
    if not added:
        return rows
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
    index = next(
        (
            i
            for i, (p, q, t) in enumerate(rows)
            if "parent" not in p and p.get("role") not in surfaces
        ),
        len(rows),
    )
    return reindex(
        rows + added,
        [
            *range(index),
            *range(len(rows), len(rows) + len(added)),
            *range(index, len(rows)),
        ],
    )
