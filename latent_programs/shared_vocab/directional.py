"""Local, signed votes for edge directions near a crown and shoulders.

The two tables are measured from the project's own marked examples by
measure_directions.py. Each integer refers to a cell and a normal angle.
No external features, RGB values, instance codes or reference crops.
"""

import json
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np

from .figures import stance, torso

DIAMETERS = (6, 7.5, 9, 11, 13, 16, 19, 23, 28, 34, 41, 50, 61)
GRID = 12
TABLE = Path(__file__).resolve().parents[1] / "run/shared_vocab/direction_rules.json"


def directions(gray, step=2):
    """Interpolate gradient magnitude into six unsigned normal directions."""
    im = gray.astype("f")
    dx = cv.Sobel(im, cv.CV_32F, 1, 0, ksize=1)
    dy = cv.Sobel(im, cv.CV_32F, 0, 1, ksize=1)
    magnitude, angle = cv.cartToPolar(dx, dy)
    angle *= 6 / np.pi
    lower = angle.astype("i")
    fraction = angle - lower
    rows = np.arange(magnitude.size)
    hist = np.zeros((magnitude.size, 6), "f")
    weights = magnitude**0.75
    hist[rows, lower.ravel() % 6] = (weights * (1 - fraction)).ravel()
    hist[rows, (lower.ravel() + 1) % 6] = (weights * fraction).ravel()
    cells = cv.GaussianBlur(hist.reshape(*gray.shape, 6), (9, 9), 1.92)[::step, ::step]
    energy = cv.blur((cells**2).sum(-1), (3, 3))
    return np.clip(cells / np.sqrt(energy[..., None] + 5), 0, 0.78).astype("f")


@lru_cache(maxsize=1)
def tables():
    rules = json.loads(TABLE.read_bytes())
    return tuple(
        np.asarray(rules[name], dtype="f") / rules["units"]
        for name in ("repeat", "contrast")
    )


def peaks(gray, repeat, *, minimum=1.04):
    """Use the same grid at every scale, allowing a shoulder to cross the frame."""
    matches = []
    for d in DIAMETERS:
        if d > min(gray.shape) * 0.55:
            break
        scale = 16 / d
        small = cv.resize(
            gray,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv.INTER_CUBIC if scale > 1 else cv.INTER_AREA,
        )
        padded = cv.copyMakeBorder(
            directions(small), 4, 14, 10, 10, cv.BORDER_CONSTANT, value=0
        )
        for iy, ix in [(0, 0), (1, 0), (0, 1), (1, 1)]:
            grid = padded[iy::2, ix::2]
            if min(grid.shape[:2]) < GRID:
                continue
            votes = cv.matchTemplate(grid, repeat, cv.TM_CCORR)
            yy, xx = np.where(
                (votes >= minimum) & (votes == cv.dilate(votes, np.ones((3, 3), "u1")))
            )
            for y, x in zip(yy, xx, strict=True):
                a, b = (x * 4 + ix * 2 + 2) / scale, (y * 4 + iy * 2 + 6) / scale
                matches.append(
                    (
                        float(votes[y, x]),
                        a,
                        b,
                        d,
                        grid[y : y + GRID, x : x + GRID].copy(),
                    )
                )
    keep = []
    for row in sorted(matches, key=lambda q: -q[0]):
        if any(
            (row[1] - x) ** 2 + (row[2] - y) ** 2 < (0.6 * max(row[3], d)) ** 2
            for _, x, y, d, _ in keep
        ):
            continue
        keep.append(row)
        if len(keep) >= 12:
            break
    return keep


def propose(gray):
    """Require the entire pattern to beat lookalikes before fitting any polygons."""
    repeat, contrast = tables()
    for raw, x, y, d, grid in peaks(gray, repeat):
        evidence = grid * (contrast + 0.65 * repeat)
        score = float(evidence.sum())
        if score < 3.45:
            continue
        body, shoulders = torso(gray, x, y, d)
        if shoulders < 0.14:
            continue
        theta = np.arange(12) * np.pi / 6
        head = np.column_stack(
            [x + 0.51 * d * np.sin(theta), y - 0.61 * d * np.cos(theta)]
        )
        parts = [("person", body), ("person_head", head)]
        support, legs, sides = stance(gray, x, y, d)
        if y + 4 * d < len(gray) and support > 0.22 and min(sides) > 0.14:
            parts.extend(("leg", q) for q in legs)
        yield (
            score,
            [(name, np.clip(poly, 0, gray.shape[1::-1])) for name, poly in parts],
            {
                "repeat": round(raw, 4),
                "shoulder_support": round(float(shoulders), 4),
                "direction_votes": {
                    name: round(float(region.sum()), 4)
                    for name, region in [
                        ("crown", evidence[:4]),
                        ("neck", evidence[4:7]),
                        ("torso", evidence[7:]),
                    ]
                },
            },
        )
