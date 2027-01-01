"""Experimental search for siblings of independently detected round objects."""

import cv2 as cv
import numpy as np

from .contour_feedback import _directions
from .shape_search import insert_families

ROLES = ("orange", "donut", "bowl", "clock")
ANGLE = np.arange(24) * (np.pi / 12)
UNIT = np.column_stack([np.cos(ANGLE), np.sin(ANGLE)])


def _sites(shape, known, axes, reach):
    """Propose centers near a neighbor, excluding the already claimed cores."""
    h, w = shape
    yy, xx = np.indices((h, w))
    points = np.column_stack((xx.ravel(), yy.ravel())) + 0.5
    inside = np.minimum(points, [w, h] - points) >= axes * 0.78
    points = points[inside.all(1)]
    far = np.full(len(points), np.inf)
    for center, radius in known:
        offset = (points - center) / (axes + radius)
        far = np.minimum(far, (offset**2).sum(1))
    return points[(far > 0.79**2) & (far < reach**2)]


def _score(field, centers, axes):
    # Ask for edges perpendicular to the expected outline, including support
    # on opposite sides. A straight isolated edge is insufficient.
    normals = UNIT / axes
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    points = centers[:, None, :] + UNIT * axes - 0.5
    sampled = cv.remap(field, points.astype("f"), None, cv.INTER_LINEAR)
    alignment = np.abs((sampled * normals).sum(2))
    cross = np.abs((sampled * normals[:, ::-1] * [1, -1]).sum(2))
    support = np.maximum(0, alignment - 0.35 * cross)
    opposite = np.minimum(support[:, :12], support[:, 12:])
    return 0.65 * support.mean(1) + 0.35 * opposite.mean(1)


def _neighbors(field, shapes, axes, minimum, reach):
    points = _sites(field.shape[:2], shapes, axes, reach)
    if not len(points):
        return
    ranked = []
    for factor in (0.83, 1.0, 1.17):
        radius = axes * factor
        # Chunk remaps to stay within OpenCV's signed coordinate limit.
        scores = np.concatenate(
            [
                _score(field, points[j : j + 4096], radius)
                for j in range(0, len(points), 4096)
            ]
        )
        ranked.extend(
            (scores[j], points[j], radius) for j in np.flatnonzero(scores >= minimum)
        )
    kept = list(shapes)
    for score, center, radius in sorted(ranked, key=lambda v: -v[0]):
        if any(np.linalg.norm((center - c) / (radius + r)) < 0.79 for c, r in kept):
            continue
        kept.append((center, radius))
        yield score, center, radius
        if len(kept) >= len(shapes) + 6:
            break


def rounds(
    rows, size, rgb, *, passes=3, minimum=0.43, reach=1.55, trace=False, witnesses=1
):
    """Use accepted siblings as spatial support on the next pass only."""
    if not 1 <= passes <= 8:
        raise ValueError("Use between one and eight passes")
    size = np.asarray(size)
    frame = np.array(rgb.shape[1::-1])
    field = None
    prior = {}
    for step in range(passes):
        candidates = []
        for name in ROLES:
            known = []
            for part, q, _ in rows:
                if part.get("role") == name:
                    poly = np.asarray(q) * frame / size
                    known.append(
                        ((poly.max(0) + poly.min(0)) / 2, np.ptp(poly, axis=0) / 2)
                    )
            if len(known) < 2:
                continue
            # Freeze the size prior on the starting generation to limit drift.
            if name not in prior:
                prior[name] = np.median([a for _, a in known], axis=0)
            axes = prior[name]
            if min(axes) < 3 or max(axes) > min(axes) * 2.2:
                continue
            known = [(c, a) for c, a in known if np.all(abs(a / axes - 1) < 0.4)]
            if len(known) < 2:
                continue
            if field is None:
                field = _directions(rgb)
            for score, center, radius in _neighbors(field, known, axes, minimum, reach):
                nearby = sum(
                    np.linalg.norm((c - center) / (a + radius)) < 1.75 for c, a in known
                )
                if witnesses > 1 and nearby < witnesses:
                    continue
                q = np.clip((center + UNIT[::2] * radius) / frame, 0, 1)
                candidates.append(
                    (
                        score,
                        [(name, q)],
                        "neighbor with opposed radial edges",
                        {
                            "pass": step + 1,
                            "seeds": len(known),
                            "nearby": int(nearby),
                            "prior_axes": axes.tolist(),
                        },
                    )
                )
        revised = insert_families(rows, size, candidates, trace=trace)
        yield revised
        if revised is rows:
            for _ in range(passes - step - 1):
                yield rows
            break
        rows = revised
