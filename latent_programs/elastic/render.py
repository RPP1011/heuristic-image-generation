"""Retain the earlier pair checks but measure overlaps using actual warped polygons."""

import cv2
import numpy as np

from discovery.geometry import SQUARE, matrix
from framing.diagnosis import compare
from recurrence.render import run
from referents.placement import analyze

from .data import CACHE
from .studio import MODELS, encode, programs, write

LABELS = ("recurrence", "fixed", "bent")


def footprint(group):
    parts = [p for p in group["parts"] if p["opacity"] >= 16]
    centers = np.array([[p["x"], p["y"]] for p in parts])
    corners = centers[:, None, :] + 4 * SQUARE
    if "warp" in parts[0]:
        corners += 0.04 * np.array([p["warp"] for p in parts])
    m = matrix(group)
    xy = corners @ m[:2, :2].T + m[:2, 2]
    # At four samples per axis, resolve the true quads including adjoining edges.
    mask = np.zeros((1024, 1024), "uint8")
    cv2.fillPoly(mask, list(np.rint((4 * xy - 0.5) * 16).astype("i4")), 1, shift=4)
    x, y = xy.transpose(2, 0, 1)
    area = (x * np.roll(y, -1, 1) - y * np.roll(x, -1, 1)).sum() / 2
    return mask, float(area / 256**2)


def measure(z, relation):
    (a, x), (b, y) = map(footprint, z["groups"][1:])
    overlap = int((a & b).sum())
    return [
        *analyze(z, relation),
        *compare(x, y),
        overlap / 16,
        float(overlap / min(a.sum(), b.sum())),
    ]


if __name__ == "__main__":
    run(
        models=MODELS,
        planner=programs,
        writer=write,
        cache=CACHE,
        labels=LABELS,
        encoder=encode,
        metrics=measure,
    )
