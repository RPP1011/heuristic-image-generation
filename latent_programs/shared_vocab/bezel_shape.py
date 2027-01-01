"""Identify display frames from opposing edges and support below the screen."""

import json
from functools import lru_cache

import numpy as np

from .display_shape import _below, _profiles
from .notebook_shape import _deck, _keys, _sample, _screens
from .profile_shape import HERE
from .terrain_shape import evaluate, unpack


def describe(g, q):
    """Summarize the four independent transitions, picture and space underneath."""
    a, b, c, d = q
    u = (b - a + c - d) / 2
    v = (d - a + c - b) / 2
    w, h = np.linalg.norm(u), np.linalg.norm(v)
    t, k, _ = _profiles(g, q)
    rim = t[np.arange(4), k]
    interior = _sample(g, q)
    inside = t[:, :5]
    outside = t[:, 18:24]
    dark = rim.mean(1)
    light = t.mean(2)[:, 6:17].max(1)
    edge = t[:, 6:19].mean(2)
    step = t[:, 5:15] - t[:, 2:12]
    out = [
        w,
        h,
        w / h,
        abs(u @ v) / (w * h),
        abs(u[1]) / w,
        abs(v[0]) / w,
        abs(a[1] - b[1] - d[1] + c[1]) / w,
        q[:, 1].mean() / len(g),
        min(a[1], b[1]) / w,
        (len(g) - max(c[1], d[1])) / w,
        rim.std(),
        np.std(t[:, :, 4:-4]),
        dark.max() - dark.min(),
        np.std(edge.mean(0)),
        interior.mean() - rim.mean(),
        interior.mean() - light.mean(),
        abs(interior.mean() - rim.mean()),
    ]
    for col in [
        dark,
        light,
        light - dark,
        rim.std(1),
        k,
        abs(k - 8),
        inside.mean((1, 2)) - dark,
        outside.mean((1, 2)) - dark,
        inside.mean((1, 2)) - light,
        outside.mean((1, 2)) - light,
        abs(inside.mean((1, 2)) - outside.mean((1, 2))),
        inside.std((1, 2)),
        outside.std((1, 2)),
        t.std(2).min(1),
        abs(step.mean(2)).max(1),
        abs(step).mean(2).max(1),
        np.clip(step / 30, -1, 1).mean(2).max(1),
        np.clip(-step / 30, -1, 1).mean(2).max(1),
        abs(step.mean(2)).max(1) / (3 + abs(step).mean(2).max(1)),
        np.max(t[:, 4:12].std(2), axis=1) - rim.std(1),
    ]:
        out.extend(
            [col.mean(), col.std(), col.min(), col.max(), col[2], (col[1] + col[3]) / 2]
        )
    near = _below(g, q, 0.075, 0.25)
    far = _below(g, q, 0.26, 0.5)
    neck = near[:, 17:24].mean(1)
    sides = np.minimum(near[:, 3:12].mean(1), near[:, 29:38].mean(1))
    out.extend(
        [
            (sides - neck).mean(),
            (sides - neck).max(),
            (sides - neck).min(),
            (sides - neck > 22).mean(),
        ]
    )
    for part in [
        interior[2:-2, 3:-3],
        near,
        far,
        _below(g, q, 0.5, 0.7),
        _below(g, q, -0.24, -0.08),
    ]:
        dx = abs(np.diff(part, axis=1))
        dy = abs(np.diff(part, axis=0))
        out.extend(
            [
                part.mean(),
                part.std(),
                part.min(),
                part.max(),
                (part > 230).mean(),
                (part < 35).mean(),
                dx.mean(),
                dy.mean(),
                dx.std(),
                dy.std(),
                dx.mean() / (dy.mean() + 1),
                dx.mean(0).max(),
                dy.mean(1).max(),
                part.std(0).mean(),
                part.std(1).mean(),
                part.mean(0).std(),
                part.mean(1).std(),
                abs(part[:, ::-1] - part).mean(),
            ]
        )
    deck = _deck(g, q)
    out.extend([deck[0] if deck else 0, int(bool(deck and deck[2]))])
    return np.asarray(out, "f").astype(float)


def context(gray):
    """Summarize edge changes across rows and columns of the whole frame."""
    from .terrain_shape import features, grid

    out = []
    for v in [gray, gray[:, ::-1]]:
        h = grid(v)
        # Each pass pools ten columns starting at the corresponding side.
        out.append(np.r_[features(h), features(h.transpose(1, 0, 2)[:10])])
    return np.array(out).astype("f").astype(float).mean(0)


@lru_cache(maxsize=1)
def parameters():
    return {
        k: unpack(v)
        for k, v in json.loads((HERE / "bezel_votes.json").read_bytes()).items()
    }


def candidates(gray):
    if min(gray.shape) < 32 or np.ptp(gray) < 25:
        return []
    params = parameters()
    measured = []
    for q in _screens(gray, broad=True):
        x = describe(gray, q)
        score = float(evaluate(x, params["panel"]))
        if score < 0.15:
            continue
        measured.append(
            (
                score,
                q,
                float(evaluate(x, params["lid"])),
                float(evaluate(x, params["tv"])),
            )
        )
    if not measured:
        return []
    room = float(evaluate(context(gray), params["desk"]))
    return [(score, q, lid, tv, room) for score, q, lid, tv in measured]


def _project(g, q):
    """Measure a shallow keyboard plane when an oblique view hides a side edge."""
    from .notebook_shape import _read

    c, d = q[2:]
    u = c - d
    v = np.array([-u[1], u[0]])
    h = (c + d) * 0.5
    positions = np.linspace(-0.46, 0.46, 38)
    depth, tilt = np.mgrid[0.235:0.625:0.022, -0.14:0.15:0.035].reshape(2, -1)
    samples = (
        h
        + positions[:, None] * u
        + (depth[:, None] + tilt[:, None] * positions)[..., None] * v
    )
    delta = v * (0.016 + 0.36 / np.linalg.norm(u))
    step = np.clip((_read(g, samples + delta) - _read(g, samples - delta)) / 24, -1, 1)
    score = abs(step.mean(1)) - 0.65 * abs(depth - 0.405) - 0.42 * abs(tilt)
    j = score.argmax()
    if score[j] < 0.24:
        return
    x = np.array([0.61, -0.61])[:, None]
    return np.vstack(
        [
            h + 0.065 * v - 0.555 * u,
            h + 0.065 * v + 0.555 * u,
            h + x * u + (depth[j] + tilt[j] * x) * v,
        ]
    )


def assemble(g, q, lid, tv):
    from .pedestal_shape import support

    width = np.linalg.norm(q[2] - q[3])
    center = q.mean(0)

    def bounded(pts):
        return np.clip(pts + 0.5, 0, g.shape[::-1])

    # Put the aperture just inside the measured contour. Look for a
    # projecting surface in the local coordinate system of the bottom edge.
    display = bounded(center + 0.965 * (q - center))
    case = center + (q - center) * [1.088, 1.135]
    deck_fit = _deck(g, q)
    if (
        (lid > 3.2 and lid > tv + 1)
        or (lid > 2 and tv < -0.5)
        or (lid > 0 and deck_fit and tv < 1.6)
    ):
        deck = deck_fit[1] if deck_fit else _project(g, q)
        if deck is None or deck[:, 1].max() > len(g) + 0.18 * width:
            return
        body = bounded(np.vstack([case[:2], deck[1], deck[2], deck[3], deck[0]]))
        parts = [("laptop", body), ("display", display)]
        keys = _keys(_sample(g, deck), deck)
        if keys is not None:
            parts.append(("laptop_keyboard", bounded(keys)))
        return parts
    if tv < -0.3:
        return
    body = bounded(case)
    parts = [("tv", body), ("display", display)]
    foot = support(g, body)
    if foot is not None:
        parts.append(("monitor_stand", foot))
    return parts


def same(q, p):
    return np.linalg.norm(q.mean(0) - p.mean(0)) < 0.44 * max(
        np.ptp(q[:, 0]), np.ptp(p[:, 0])
    )


def select(g, measurements):
    result = []
    seen = []
    for score, q, lid, tv, room in sorted(measurements, key=lambda r: -r[0]):
        if room < 0.8 or score + 0.67 * room < 2.65 or score < 0.65:
            continue
        if any(same(q, p) for p in seen):
            continue
        a, b, c, d = q
        aspect = np.linalg.norm(b - a + c - d) / np.linalg.norm(d - a + c - b)
        if not 1.18 < aspect < 2.08 and not (lid > 3 and 1.05 < aspect < 1.18):
            continue
        pane = _sample(g, q)[2:-2, 3:-3]
        bars = np.minimum(pane[:, :-6], pane[:, 6:]) - pane[:, 3:-3]
        if (
            (bars > 42).mean(0).max() > 0.90
            or ((pane > 239).mean() > 0.67 and (room < 2 or score < 2))
            or ((pane > 239).mean() > 0.94 and _deck(g, q) is None)
        ):
            continue
        parts = assemble(g, q, lid, tv)
        if parts is None:
            continue
        seen.append(q)
        result.append((score, room, [(role, v / g.shape[::-1]) for role, v in parts]))
    return result


RULE = "four-sided display with bezel profiles and support below the panel"


def insert(rows, size, found, *, trace=False):
    """Keep earlier recognized families and remove duplicate anonymous panels."""
    from .object_shapes import FORMS, generic_panels, reindex

    added = []
    for score, room, parts in found:
        display = parts[1][1] * size
        if len(rows) + len(added) + len(parts) > 96 or any(
            p.get("role") in ("tv", "display", "laptop", "oven_door", "window_pane")
            and same(display, np.asarray(poly))
            for p, poly, _ in rows + added
        ):
            continue
        parent = len(rows) + len(added)
        for j, (role, outline) in enumerate(parts):
            part = {"role": role, "form": FORMS[role]}
            if j:
                part["parent"] = parent
            details = {
                "method": "RGB rules",
                "rule": RULE,
                "inferred_role": role,
                "fit": round(score, 5),
                "context": round(room, 5),
                "uncertain": True,
            }
            added.append((part, outline * size, details if trace else RULE))
    if not added:
        return rows
    full = rows + added
    roots = {}
    for i, (p, _, _) in enumerate(full):
        roots[i] = roots[p["parent"]] if "parent" in p else i
    excluded = set(generic_panels(full, roots, set()))
    return reindex(full, [i for i, root in roots.items() if root not in excluded])
