"""Verify round siblings by comparing radial transitions with tangential ones."""

import cv2 as cv
import numpy as np

from . import repeat_feedback as search
from .shape_search import insert_families


def support(gray, center, radius):
    """Inspect the full ring at several distances on both sides of the edge."""
    distance = np.linspace(0.1, 1.35, 14)[:, None, None]
    sites = center + search.UNIT[None] * radius * distance - 0.5
    z = cv.remap(
        gray, sites.astype("f"), None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
    ).astype("f")
    diff = np.diff(z, axis=0)
    around = np.roll(z, 1, axis=1) - z
    radial = np.mean(abs(diff)) / (np.mean(abs(around)) + 3)
    edge = z[-2:].mean(0) - z[7:10].mean(0)
    agreement = abs(edge.mean()) / (np.mean(abs(edge)) + 5)
    return float(radial), float(agreement)


def propose(rows, size, rgb, *, control=False):
    groups = {}
    scale = np.array(rgb.shape[1::-1]) / size
    for part, q, _ in rows:
        role = part.get("role")
        if role in search.ROLES:
            poly = np.asarray(q) * scale
            groups.setdefault(role, []).append(
                ((poly.max(0) + poly.min(0)) / 2, np.ptp(poly, axis=0) / 2)
            )
    field = None
    for name, known in groups.items():
        if len(known) < 2:
            continue
        axes = np.median([a for _, a in known], axis=0)
        if min(axes) < 3 or max(axes) > min(axes) * 2.2:
            continue
        known = [(c, a) for c, a in known if np.all(abs(a / axes - 1) < 0.4)]
        if len(known) < 2:
            continue
        if field is None:
            field = search._directions(rgb)
            gray = rgb.astype("f").mean(2)
        for score, center, radius in search._neighbors(field, known, axes, 0.40, 1.65):
            nearby = sum(
                np.linalg.norm((center - c) / (radius + a)) < 1.75 for c, a in known
            )
            radial, agreement = support(gray, center, radius)
            if not control:
                if nearby < 2 and (score < 0.43 or len(known) > 2):
                    continue
                if radial < 0.65 or agreement < 0.4:
                    continue
            poly = np.clip(
                (center + search.UNIT[::2] * radius) / rgb.shape[1::-1], 0, 1
            )
            yield (
                score,
                [(name, poly)],
                "repeated outline with coherent radial change",
                {"nearby": int(nearby), "radial": radial, "agreement": agreement},
            )


def refine(rows, size, rgb, *, trace=False, control=False):
    candidates = list(propose(rows, size, rgb, control=control))
    return insert_families(rows, size, candidates, trace=trace)
