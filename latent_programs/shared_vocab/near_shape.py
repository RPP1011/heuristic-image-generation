"""Score small figures from the surrounding edge field without a scene-class gate."""

import json
from functools import lru_cache

import cv2 as cv
import numpy as np

from . import march_shape, pedestrian_shape
from .profile_shape import HERE, field

LEVELS = (11.0, 13.5, 16.5, 20.0, 24.0, 29.0, 35.0, 42.0, 51.0, 62.0)
STEPS = 10
WIDTH = 9
HEIGHT = 14


def grid(g, h):
    # Sample a fixed number of edge cells along the height of a possible body.
    scale = 2 * STEPS / h
    sized = cv.resize(
        g,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv.INTER_AREA if scale < 1 else cv.INTER_LINEAR,
    )
    a = field(sized)
    return cv.copyMakeBorder(a, 2, 2, WIDTH // 2, WIDTH // 2, cv.BORDER_CONSTANT)


def scans(g, weights, *, threshold=-np.inf, limit=20, patches=False, grids=None):
    choices = []
    for h in LEVELS:
        if h > len(g):
            break
        step = h / STEPS
        a = grid(g, h) if grids is None else grids[h]
        if a.shape[0] < HEIGHT:
            continue
        val = cv.matchTemplate(a, weights, cv.TM_CCORR)
        best = cv.dilate(val, np.ones((5, 3), "u1"))
        yy, xx = np.where((val >= threshold) & (best == val))
        for j in np.argsort(-val[yy, xx])[:limit]:
            u, v = xx[j], yy[j]
            x = (u + 0.25) * step
            t = (v - 0.25) * step
            if min(x, g.shape[1] - x) < 0.075 * h:
                continue
            choices.append(
                (
                    float(val[v, u]),
                    float(x),
                    float(t),
                    h,
                    a[v : v + HEIGHT, u : u + WIDTH] if patches else None,
                )
            )
    keep = []
    for row in sorted(choices, key=lambda t: -t[0]):
        _, x, t, h, _ = row
        if any(
            abs(x - u) < 0.16 * max(h, d)
            and abs(t + h * 0.5 - y - d * 0.5) < 0.30 * max(h, d)
            and min(h, d) > 0.53 * max(h, d)
            for _, u, y, d, _ in keep
        ):
            continue
        if patches:
            row = (*row[:4], row[-1].copy())
        keep.append(row)
        if len(keep) >= limit:
            break
    return keep


def describe(g, positions):
    """Verify the head, torso, leg area and their continuations on both sides."""
    x, t, h = np.asarray(positions).T[:, :, None, None]
    u = (np.arange(27) - 13) / 32
    v = (np.arange(48) - 7.5) / 32
    mx = np.broadcast_to(x + h * u - 0.5, (len(h), 48, 27)).astype("f")
    my = np.broadcast_to(t + h * v[:, None] - 0.5, (len(h), 48, 27)).astype("f")
    z = cv.remap(
        g,
        mx.reshape(-1, 27),
        my.reshape(-1, 27),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    ).astype("f")
    z = cv.GaussianBlur(z, (3, 3), 0.72).reshape(-1, 48, 27)
    a = z[:, 1:-1, 1:-1]
    dx = z[:, 1:-1, 2:] - z[:, 1:-1, :-2]
    dy = z[:, 2:, 1:-1] - z[:, :-2, 1:-1]
    ax, ay = abs(dx), abs(dy)
    # Pool symmetric flank measurements. Either polarity can support a boundary.
    l, r = dx[:, :, :12][:, :, ::-1], -dx[:, :, 13:]
    inner = a[:, :, 11:14].mean(2)
    outer = np.concatenate([a[:, :, :4], a[:, :, -4:]], axis=2)
    noise = np.concatenate([ax[:, :, :4], ax[:, :, -4:]], axis=2).mean(2)
    mid = ax[:, :, 10:15].mean(2)
    core = ay[:, :, 9:16].mean(2)
    flank = np.concatenate([l[:, :, :7], r[:, :, :7]], axis=2)
    side = abs(flank).mean(2)
    values = [
        side,
        core,
        noise,
        mid,
        side / (noise + 4),
        side / (mid + 4),
        side / (core + 4),
        core / (noise + 4),
        abs(inner - outer.mean(2)) / (outer.std(2) + 9),
        outer.std(2),
        abs(outer[:, :, :4].mean(2) - outer[:, :, 4:].mean(2)),
        abs(flank.mean(2)) / (side + 2),
    ]
    for start, end in ((0, 4), (2, 8)):
        b = l[:, :, start:end]
        c = r[:, :, start:end]
        both = np.maximum(
            np.minimum(b.max(2), c.max(2)), np.minimum(-b.min(2), -c.min(2))
        )
        either = np.maximum(abs(b).max(2), abs(c).max(2))
        symmetry = np.minimum(abs(b).mean(2), abs(c).mean(2))
        values.extend(
            [
                both / (either + 2),
                both / (noise + 4),
                symmetry / (noise + 3),
                symmetry / (mid + 3),
            ]
        )
    features = []
    for k, piece in enumerate(
        (
            slice(1, 7),
            slice(7, 13),
            slice(13, 20),
            slice(20, 27),
            slice(27, 33),
            slice(33, 39),
            slice(39, 45),
            slice(7, 39),
        )
    ):
        for val in values:
            features.append(val[:, piece].mean(1))
        for plane in [dx, dy]:
            center = plane[:, piece, 7:18]
            sides = np.concatenate([plane[:, piece, :7], plane[:, piece, -7:]], axis=2)
            peak = abs(center.mean(1)).max(1)
            strength = abs(center).mean((1, 2))
            bg = abs(sides).mean((1, 2))
            features.extend(
                [
                    peak,
                    peak / (strength + 3),
                    abs(center.mean(2)).max(1),
                    strength / (bg + 3),
                    bg,
                ]
            )
        if k == 7:
            for val in values:
                features.extend(
                    [val[:, piece].std(1), val[:, piece].min(1), val[:, piece].max(1)]
                )
    # A column or window continues straight beyond the apparent head or foot.
    for span in [dx[:, 2:44, 5:20], dx[:, 7:39, 5:20]]:
        lines = abs(span.mean(1)) / (abs(span).mean(1) + 7)
        for half in [
            np.maximum(lines[:, :7], lines[:, -7:][:, ::-1]),
            np.minimum(lines[:, :7], lines[:, -7:][:, ::-1]),
        ]:
            features.extend([half.max(1), half.mean(1)])
    for band in [
        a[:, 1:7, 9:16],
        a[:, 7:13, 9:16],
        a[:, 13:25, 9:16],
        a[:, 25:39, 9:16],
        a[:, 39:45, 9:16],
    ]:
        features.extend([band.std((1, 2)), band.std(1).mean(1), band.std(2).mean(1)])
    # A small crown often has a short curved edge crossing the central axis.
    for group in [slice(3, 10), slice(10, 15), slice(35, 42)]:
        for width in (1, 3, 7):
            line = dy[:, group, 12 - width : 13 + width]
            features.extend([abs(line.mean(2)).max(1), abs(line).mean((1, 2))])
    return np.column_stack(features).astype("f")


@lru_cache(maxsize=1)
def parameters():
    return json.loads((HERE / "near_votes.json").read_bytes())


def evaluate(xs, model):
    """Sum one threshold path per tree. Inference needs no learning library."""
    result = []
    for row in xs.tolist():
        score = model["intercept"]
        for tree in model["checks"]:
            test = tree[0]
            while isinstance(test, list):
                index, cut, left, right = test
                test = tree[left if row[index] <= cut else right]
            score += test
        result.append(score)
    return result


@lru_cache(maxsize=1)
def templates():
    return [np.asarray(parameters()[key], "f") / 1e5 for key in ("narrow", "template")]


def proposals(g):
    """Both figure templates use the same measured fields."""
    if min(g.shape) < 12:
        return []
    grids = {h: grid(g, h) for h in LEVELS if h <= len(g)}
    rows = {}
    for k, template in enumerate(templates()):
        for s, x, t, h, _ in scans(g, template, limit=15, grids=grids):
            v = s - 8.65 if k == 0 else 2.6 * (s - 3.75)
            if v >= -1.15:
                rows.setdefault((x, t, h), [-1.15, -1.15])[k] = v
    if not rows:
        return []
    scores = evaluate(describe(g, list(rows)), parameters())
    return [
        (x, t, h, s, n, w)
        for ((x, t, h), (n, w)), s in zip(rows.items(), scores, strict=True)
        if s >= -1.65
    ]


def votes(rows):
    """Reward detection of one body by both scans on neighboring scales."""
    for x, t, h, z, n, w in rows:
        if n == -1.15 or w == -1.15:
            for u, y, d, _, a, b in rows:
                if (
                    abs(x - u) > 0.12 * h
                    or abs(t + h * 0.5 - y - d * 0.5) > 0.13 * h
                    or min(d, h) < 0.72 * max(d, h)
                ):
                    continue
                if n == -1.15 and a > -1.15:
                    n = a - 0.2
                if w == -1.15 and b > -1.15:
                    w = b - 0.2
        vote = max(n, w) + 0.34 * min(n, w)
        if z + vote >= -1.95:
            yield x, t, h, z, vote


PROTECTED = frozenset(
    [
        "person",
        "person_head",
        "traffic_light",
        "chair",
        "bottle",
        "clock",
        "dog",
        "bird",
        "bowl",
        "umbrella",
        "cat",
        "refrigerator",
        "book",
        "car",
        "train",
        "tv",
        "oven",
        "laptop",
        "giraffe",
        "boat",
        "bus",
        "bicycle",
    ]
)


def occupied(rows, lo, hi):
    """Keep measured foreground subjects independent."""
    for part, q, _ in rows:
        if part.get("role") not in PROTECTED:
            continue
        tl, br = np.min(q, 0), np.max(q, 0)
        area = np.maximum(0, np.minimum(hi, br) - np.maximum(lo, tl)).prod()
        if area > 0.35 * min((br - tl).prod(), (hi - lo).prod()):
            return True
    return False


def check(g, x, t, h):
    """Compare nearby heights. Return the independent head peak."""
    u = (np.arange(24) - 11.5) / 20
    v = (np.arange(34) - 16.5) / 20
    mag = np.array([0.86, 0.956, 1.06, 1.18])[:, None, None]
    mx = np.broadcast_to(x - 0.5 + h * mag * u, (4, 34, 24)).astype("f")
    my = np.broadcast_to(t + 0.5 * h - 0.5 + h * mag * v[:, None], (4, 34, 24)).astype(
        "f"
    )
    y = cv.remap(
        g,
        mx.reshape(-1, 24),
        my.reshape(-1, 24),
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REPLICATE,
    )
    hist = field(y)
    values = []
    for j, w in enumerate(templates()):
        z = cv.matchTemplate(hist, w, cv.TM_CCORR)[
            np.arange(4)[:, None] * 17 + np.arange(4)
        ]
        score = (z - (8.65 if j == 0 else 3.75)) * (1 if j == 0 else 2.6)
        values.append(score.max((1, 2)).mean())
    offsets = [
        (x + dx * h, t + dy * h, h * scale)
        for scale in [0.91, 1, 1.09]
        for dx in [-0.041, 0, 0.041]
        for dy in [-0.035 + (0.5 - 0.5 * scale), 0.035 + (0.5 - 0.5 * scale)]
    ]
    zz = evaluate(describe(g, offsets), parameters())
    # Hold the older detector's initial vote constant to isolate its shape evidence.
    obs, peak = march_shape.measurements(g, (4.5, x - 0.5, t + h - 0.5, h))
    value = float(march_shape.evaluate(obs))
    return (
        float(np.mean(values)),
        float(np.mean(zz)),
        max(zz),
        float(obs[1]),
        value,
        float(obs[2]),
        float(obs[5]),
    ), peak


def evidence(g, source, rows, size, candidates):
    found = []
    scale = size / np.array(g.shape[::-1])
    for x, t, h, z, vote in votes(candidates):
        if occupied(rows, scale * [x - h * 0.14, t], scale * [x + h * 0.14, t + h]):
            continue
        a, peak = check(g, x, t, h)
        b = a
        if source is not None and max(source.shape) >= 240:
            sx = source.shape[1] / g.shape[1]
            sy = len(source) / len(g)
            b, _ = check(source, x * sx, t * sy, h * sy)
        found.append((x, t, h, z, vote, a, b, peak))
    return found


RULE = "local figure with crown and stance"


def confidence(ev):
    """Combine scan scores with nearby offsets and the independent crown check."""
    _, _, _, z, r, a, b, _ = ev

    def pooled(obs):
        short, mean, best, head, stance, rel, alt = obs
        return (
            0.25 * short
            + 0.54 * mean
            + 0.23 * best
            + 0.63 * head
            + 0.32 * stance
            + 0.1 * alt
            + 0.17 * rel
        )

    raw = z + 0.85 * r + 0.90 * (a[3] - 3) + 0.45 * a[4] + 0.15 * a[5] + 0.09 * a[6]
    return (
        0.7 * pooled(b)
        + 0.13 * pooled(a)
        + b[4] * 0.53
        + b[5] * 0.15
        + b[3] * 0.48
        + 0.17 * raw
    )


def same(ev, other):
    x, t, h, z, _, _, a, _ = ev
    u, y, d, v, _, _, b, _ = other
    return (
        min(h, d) > 0.71 * max(h, d)
        and h != d
        and abs(x - u) < 0.083 * min(h, d)
        and abs(t - y) < 0.15 * min(h, d)
        and abs((t + h) - (y + d)) < 0.32 * min(h, d)
        and min(a[3], b[3]) >= 3.09
        and max(a[3], b[3]) >= 3.5
        and min(a[4], b[4]) > -0.70
        and max(a[5], b[5]) > 0
        and min(a[6], b[6]) > 0
        and max(a[6], b[6]) > 0.50
        and max(z, v) > 0.0
    )


def peers(ev, other):
    x, t, h, z, r, _, a, _ = ev
    u, y, d, v, q, _, b, _ = other
    return (
        min(h, d) > 0.60 * max(h, d)
        and 0.56 * min(h, d) < abs(x - u) < 3.3 * max(h, d)
        and abs(t + 0.17 * h - y - 0.17 * d) < 0.30 * min(h, d)
        and min(a[3], b[3]) > 2.95
        and min(a[4], b[4]) > -1.1
        and min(a[5], b[5]) > 0.0
        and min(r, q) > -1.2
        and min(z, v) > -0.95
    )


def outline(g, source, ev):
    """For the smallest figures, remeasure the crown and sides at source resolution."""
    x, t, h, _, _, _, _, (cx, cy, d) = ev
    use_fine = h <= 20 and source is not None and max(source.shape) >= 240
    frame = source if use_fine else g
    if use_fine:
        x *= frame.shape[1] / g.shape[1]
        t *= len(frame) / len(g)
        h *= len(frame) / len(g)
        _, cx, cy, d = pedestrian_shape.locate(frame, x - 0.5, t + h - 0.5, h)
    parts = march_shape.fit(frame, x, t + h, h, cx + 0.5, cy + 0.5, d)
    # Fitting the strongest internal edges generally trims the outer silhouette.
    pts = np.vstack([q for _, q in parts])
    center = (pts.min(0) + pts.max(0)) * 0.5
    return [
        (k, np.clip((center + (q - center) * [1.14, 1]) / frame.shape[::-1], 0, 1))
        for k, q in parts
    ]


def overlaps(kept, x, t, h):
    return any(
        abs(x - u) < 0.23 * max(h, d)
        and abs(t + h * 0.5 - y - 0.5 * d) < 0.40 * max(h, d)
        for u, y, d in kept
    )


def details(ev, method):
    b = ev[6]
    return {
        "confirmation": method,
        "head_vote": round(b[3], 4),
        "stance_vote": round(b[4], 4),
    }


def accepted(events):
    """Keep a strong single figure or require corroboration in scale or position."""
    kept = []
    for ev in sorted(events, key=confidence, reverse=True):
        x, t, h, _, _, _, b, _ = ev
        if overlaps(kept, x, t, h):
            continue
        score = confidence(ev)
        if score >= 5.9 and b[3] >= 3.5 and b[4] >= 1.2:
            check = "single"
        elif any(same(ev, other) for other in events):
            check = "scale"
        elif any(peers(ev, other) for other in events):
            check = "neighbor"
        else:
            continue
        kept.append((x, t, h))
        yield ev, check


def corroboration(ev, reflected, width):
    """Measure a second vote in the other direction at a comparable scale."""
    x, t, h = ev[:3]
    return max(
        (
            confidence(v)
            for v in reflected
            if abs(v[0] + x - width) < 0.14 * h
            and abs(v[1] - t) < 0.16 * h
            and min(h, v[2]) > 0.7 * max(h, v[2])
        ),
        default=-20.0,
    )


def paired(g, source, forward, backward):
    """Bring both measurements into one frame before suppressing duplicates."""
    if not forward and not backward:
        return []
    candidates = []
    for flip, events, other in ((False, forward, backward), (True, backward, forward)):
        for ev, method in accepted(events):
            x, t, h = ev[:3]
            support = corroboration(ev, other, g.shape[1])
            score = confidence(ev)
            if method == "single" and score < 6.5 and support < 4.5:
                continue
            if method != "single" and support <= 0:
                continue
            # Smaller horizontal groups often turn out to be distant trees.
            if method == "neighbor" and h < 35:
                continue
            if flip:
                x = g.shape[1] - x
            candidates.append((score, x, t, h, flip, ev, method, support))
    kept = []
    found = []
    for score, x, t, h, flip, ev, method, support in sorted(
        candidates, key=lambda row: -row[0]
    ):
        if overlaps(kept, x, t, h):
            continue
        frame = cv.flip(g, 1) if flip else g
        fine = cv.flip(source, 1) if flip and source is not None else source
        parts = outline(frame, fine, ev)
        if flip:
            parts = [(k, q * [-1, 1] + [1, 0]) for k, q in parts]
        found.append(
            (
                score,
                parts,
                {
                    **details(ev, method),
                    "mirrored": flip,
                    "opposite_vote": round(support, 4) if support > -20 else None,
                },
            )
        )
        kept.append((x, t, h))
    return found


def detect(g, source, rows, size):
    forward = evidence(g, source, rows, size, proposals(g))
    mirror = cv.flip(g, 1)
    options = proposals(mirror)
    if options:
        reflected = [
            (part, np.asarray(q) * [-1, 1] + [size[0], 0], rule)
            for part, q, rule in rows
        ]
        fine = cv.flip(source, 1) if source is not None else None
        backward = evidence(mirror, fine, reflected, size, options)
    else:
        backward = []
    return paired(g, source, forward, backward)


def insert(rows, size, found, *, trace=False):
    """A body, head and possible legs are one editable group. Never truncate it."""
    from .object_shapes import FORMS, duplicate_person

    added = []
    for score, parts, details in found:
        base = len(rows) + len(added)
        if base + len(parts) > 96 or duplicate_person(rows + added, parts[1][1] * size):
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
    return rows + added if added else rows
