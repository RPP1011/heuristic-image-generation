"""Apply a learned sky vote to a surface and its enclosing region.

The upper surface may end at an irregular boundary. Its numeric evidence
comes from horizon_features and the common region measurements. A signed
margin is evidence of agreement among tests, not a probability.
"""

import json
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np

from . import horizon_features, region_primitives, vote_rules
from .skyline_shape import ROOM, STREET


@lru_cache(maxsize=1)
def _program():
    path = Path(__file__).resolve().parents[1] / "run/shared_vocab/open_sky.json"
    return json.loads(path.read_text())


def _votes(gray):
    proposed = horizon_features.candidates(gray)
    if not proposed:
        return
    q, f = proposed[0]
    rect = np.r_[np.floor(q.min(0)), np.ceil(q.max(0))]
    features = region_primitives.measurements(gray, rect)
    features.update({k: np.array([v]) for k, v in f.items()})
    model = _program()
    margin = float(vote_rules.score(features, model)[0])
    contour = float(vote_rules.score(features, model["contour"])[0])
    return q, margin, contour, f


def _mask(shape, q):
    return cv.fillPoly(np.zeros(shape, "u1"), [np.rint(q).astype("i4")], 1) > 0


def _confirm(rgb, q, f, outdoor):
    # The geometry vote alone confuses walls and smooth indoor backdrops.
    # Check whether cool light is coherent over the upper surface or a
    # bright opening ends in a sustained band of detail.
    mask = _mask(rgb.shape[:2], q)
    r, g, b = rgb[mask].astype("f").T
    cool = ((b > r + 12) & (b > g + 4)).mean() > 0.67
    light = (
        (b - r).mean() > -8
        and f["inner_intensity"] > 152
        and f["boundary_intensity_drop"] > 18
    )
    structured = (
        f["neighbor_detail_coverage"] > 0.62 and f["outer_edge_fraction"] > 0.29
    )
    return (
        cool
        or (light and structured)
        or (outdoor and f["boundary_edge_fraction"] > 0.6)
    )


def _measure(gray, rgb, outdoor):
    result = _votes(gray)
    if result is not None:
        q, m, c, f = result
        confirmed = outdoor or c > _program()["contour"]["minimum"]
        if m <= _program()["minimum"] and not (m > 1.0 and confirmed):
            return
        if _confirm(rgb, q, f, outdoor):
            return q, m, c, "open upper surface above a measured boundary"
        return
    # A tree or building can occlude one half. Restrict this second search
    # to a clear upper run and require persistence when contrast changes.
    h, w = gray.shape
    best = None
    for x in (0, w - w // 2):
        section = gray[:, x : x + w // 2]
        if section[: h // 9].mean() < 135:
            continue
        local = _votes(section)
        if local is None:
            continue
        q, m, c, f = local
        if m < 1.15 or c < 0.6 or f["area_fraction"] < 0.17:
            continue
        stable = _votes(cv.convertScaleAbs(section, alpha=0.75, beta=32))
        if stable is None or stable[1] < _program()["minimum"]:
            continue
        before, after = _mask(section.shape, q), _mask(section.shape, stable[0])
        if (before & after).sum() < 0.60 * (before | after).sum():
            continue
        if not _confirm(rgb[:, x : x + w // 2], q, f, False):
            continue
        if best is None or best[1] < m:
            best = (
                q + [x, 0],
                m,
                c,
                "partly obscured opening stable at reduced contrast",
            )
    return best


def refine(rows, size, gray, rgb, *, trace=False):
    """Place sky behind the visible regions, preserving parent references."""
    if min(gray.shape) < 40 or len(rows) >= 96:
        return rows
    roles = {a.get("role") for a, _, _ in rows}
    if "sky" in roles or roles & ROOM:
        return rows
    outdoor = bool(
        roles & (STREET | {"airplane", "kite", "train", "surfboard", "skis"})
    )
    result = _measure(gray, rgb, outdoor)
    if result is None:
        return rows
    q, m, c, rule = result
    poly = q / gray.shape[::-1]
    if rows:
        # A substantial fraction of the proposed background must be visible.
        free = _mask(gray.shape, q)
        total = free.sum()
        for _, outline, _ in rows:
            coords = np.asarray(outline).reshape(-1, 2) / size * gray.shape[::-1]
            free &= ~_mask(gray.shape, coords)
        if free.sum() < 0.5 * total:
            return rows
    detail = {
        "method": "RGB rules",
        "rule": rule,
        "inferred_role": "sky",
        "uncertain": True,
        "margin": m,
        "contour_margin": c,
    }
    sky = ({"role": "sky", "form": "panel"}, poly * size, detail if trace else rule)
    return [sky] + [
        ({**a, "parent": a["parent"] + 1} if "parent" in a else a, p, t)
        for a, p, t in rows
    ]
