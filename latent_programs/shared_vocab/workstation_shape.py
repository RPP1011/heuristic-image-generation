"""Resolve anonymous four-edge panels using terminated rims and adjacent devices."""

import json
from functools import lru_cache

import cv2 as cv
import numpy as np

from . import child_grammar as grammar
from . import display_shape, notebook_shape
from .object_shapes import reindex
from .profile_shape import HERE


@lru_cache(None)
def rules():
    record = json.loads((HERE / "child_grammar.json").read_bytes())
    return {int(k): grammar.Rule(**v) for k, v in record["rules"].items()}, record[
        "gate"
    ]


def _rim(gray, q):
    # Search an offset band normal to each edge. The strongest persistent
    # return must stop at both ends rather than extend through the frame.
    direction = np.roll(q, -1, axis=0) - q
    length = np.linalg.norm(direction, axis=1)
    normal = direction[:, ::-1] * [1, -1] / length[:, None]
    scale = np.clip(min(length) * 0.06, 0.95, 3)
    span = np.arange(-10, 31) / 20
    loc = q[:, None] + direction[:, None] * span[:, None]
    offset = np.arange(-12, 13) / 4 * scale
    sample = (
        cv.remap(
            gray,
            (loc[:, :, None] + offset[:, None] * normal[:, None, None] - 0.5)
            .reshape(-1, 25, 2)
            .astype("f"),
            None,
            cv.INTER_LINEAR,
        )
        .reshape(4, len(span), -1)
        .astype(float)
    )
    center = sample[:, 12:29].mean(1)[:, 6:19].argmin(1) + 6

    def sharp(k):
        return np.minimum(
            1,
            (sample[np.arange(4), :, center + k] - sample[np.arange(4), :, center])
            / 30,
        )

    trough = np.minimum(sharp(-5), sharp(5))
    main = np.sort(trough[:, 12:29].mean(1))
    beyond = trough[:, [0, 1, 2, 3, 4, 5, 6, 7, 33, 34, 35, 36, 37, 38, 39, 40]]
    return main, np.sort(beyond.reshape(4, 2, -1).mean(2).ravel())


def _inspect(gray, q):
    a, b, c, d = q - 0.5
    u, v = (b - a + c - d) / 2, (d - a + c - b) / 2
    w, h = np.linalg.norm(u), np.linalg.norm(v)
    if (
        min(w, h) < 9
        or w < 12
        or abs(u @ v) > 0.16 * w * h
        or abs(u[1]) > 0.24 * w
        or abs(v[0]) > 0.18 * w
    ):
        return
    aspect, score = grammar.border(gray, q)
    _, (lo, hi, minimum) = rules()
    if not lo <= aspect <= hi or score < minimum / 2:
        return
    picture = notebook_shape._sample(gray, q - 0.5)[3:-3, 4:-4]
    near = display_shape._below(gray, q - 0.5, 0.05, 0.30)
    if picture.std() < 6 or near.std() < 15:
        return
    above = display_shape._below(gray, np.array([c, d, a, b]), 0.06, 0.25)
    main, flank = _rim(gray, q)
    return {
        "return_edge": float(score),
        "rim": np.round(main[:3], 3).tolist(),
        "beyond": np.round(flank[-2:], 3).tolist(),
        "relief": round(float(near.std() / (above.std() + 1)), 3),
    }


def _aligned(q, r):
    w, h = np.ptp(q, 0)
    u, v = np.ptp(r, 0)
    x, y = abs(q.mean(0) - r.mean(0))
    return (
        0.56 * v < h < 1.78 * v
        and y < 0.29 * (h + v)
        and 0.43 * (w + u) < x < 0.70 * (w + u)
    )


def _check(proof):
    """An isolated display needs a return on all sides and relief underneath."""
    a, b, c = proof["rim"]
    s, t = proof["beyond"]
    return (
        proof["return_edge"] >= rules()[1][2]
        and proof["relief"] >= 1
        and s < 0.12
        and t < 0.45
        and a > 0.15
        and b > 0.48
        and c > 0.6
    )


def _pair(proof, other):
    # In a bank of screens the outer casing can touch another display.
    # Require a return on both candidates and relief on the pair as a whole.
    return (
        max(proof["beyond"][0], other["beyond"][0]) < 0.12
        and min(proof["rim"][2], other["rim"][2]) > 0.25
        and min(proof["relief"], other["relief"]) > 2 / 3
        and proof["relief"] * other["relief"] > 1
        and max(proof["return_edge"], other["return_edge"]) >= rules()[1][2]
    )


def _casing(gray, q):
    # Some lines follow the inner instead of the outer boundary. Extend only
    # to the trough measured on each side, plus a narrow outer allowance.
    _, k, n = display_shape._profiles(gray, q - 0.5)
    unit = min(np.ptp(q, 0))
    offsets = np.clip((k - 8) * 0.5 + 0.03 * unit, 0, 0.18 * unit)
    outer = np.clip(display_shape._shift(q, n, offsets), 0, gray.shape[::-1])
    return outer if cv.isContourConvex(outer.astype("f")) else q


def refine(rows, size, gray, *, trace=False):
    """Convert a verified anonymous panel in place and bind a separate display."""
    scale = np.array(gray.shape[::-1]) / np.asarray(size)
    pool = {}
    for i, (part, outline, _) in enumerate(rows):
        if "parent" in part:
            continue
        q = np.asarray(outline) * scale
        if part.get("form") == "panel" and not part.get("role") and len(q) == 4:
            proof = _inspect(gray, q)
            if proof is not None:
                pool[i] = q, proof
    changed = rows.copy()
    order = []
    for i, (part, outline, _) in enumerate(rows):
        order.append(i)
        if i not in pool or len(changed) >= 96:
            continue
        q, proof = pool[i]
        paired = any(
            _aligned(q, r) and _pair(proof, other)
            for j, (r, other) in pool.items()
            if j != i
        )
        if not paired and not _check(proof):
            continue
        child = grammar.construct(q, rules()[0], gray, verify=True)
        if child is None:
            continue
        rule = (
            "terminated bezel with adjacent screen"
            if paired
            else "terminated bezel with independent support below"
        )

        def detail(name, rule=rule, proof=proof):
            return (
                {
                    "rule": rule,
                    "method": "grayscale rules",
                    "inferred_role": name,
                    "uncertain": True,
                    **proof,
                }
                if trace
                else rule
            )

        changed[i] = (
            {"form": "frame", "role": "tv"},
            _casing(gray, q) / scale,
            detail("tv"),
        )
        order.append(len(changed))
        changed.append(
            (
                {"form": "panel", "role": "display", "parent": i},
                child / scale,
                detail("display"),
            )
        )
    return reindex(changed, order) if len(changed) > len(rows) else rows
