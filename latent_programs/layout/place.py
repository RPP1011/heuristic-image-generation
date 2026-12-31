"""Place high-opacity footprints. Only the four parent coordinates can change."""

import hashlib
import json
import math
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from discovery.geometry import matrix
from framing.generate import radii
from quality.generate import DIRECTIONS

from .data import ROOT

Q = 4096
MODES = ("prior", "mean", "shuffled", "joint")
PERM = np.random.default_rng(398615).permutation(64)


@lru_cache(maxsize=1)
def weights():
    model = json.loads((ROOT / "weights.json").read_text())
    names = json.loads((ROOT / "words.json").read_text())
    effects = dict(zip(names, model["strength"], strict=True))
    return effects, model["means"], model["layouts"], json.loads(DIRECTIONS.read_text())


def strength(w):
    effect = weights()[0].get(w)
    if effect is not None:
        return effect / Q
    return 2 * math.log2(radii()[w] / Q)


def axis_sign(relation):
    theta = math.radians(weights()[3][relation][0])
    x, y = math.cos(theta), math.sin(theta)
    k = int(abs(y) > abs(x))
    return k, 1 if (x, y)[k] > 0 else -1


def variables(words, seed, axis, mode):
    a, b = words
    _, means, layouts, _ = weights()
    if mode == "mean":
        row = means[axis]
    else:
        if mode not in ("shuffled", "joint"):
            raise ValueError("Unknown layout rule")
        # One draw shared by both directions. Shuffle relative area only.
        key = f"{seed}/arrange/{min(a, b)}/{max(a, b)}/{axis}"
        j = hashlib.sha256(key.encode()).digest()[0] % 64
        row = layouts[axis][j]
        if mode == "shuffled":
            row = [layouts[axis][PERM[j]][0], *row[1:]]
    sign = 1 if a <= b else -1
    residual, r, g, t, x, y = (v / Q for v in row)
    return strength(a) - strength(b) + sign * residual, r, g, t * sign, x, y


@dataclass
class Shape:
    width: int
    height: int
    angle: int
    n: int
    vertices: np.ndarray
    centroid: np.ndarray

    def area(self, w, h):
        return self.n * 16 * w * h / (10000 * 256**2)

    def project(self, w, h):
        linear = matrix(
            {"x": 0, "y": 0, "width": int(w), "height": int(h), "angle": self.angle}
        )[:2, :2]
        vertices = self.vertices @ linear.T
        c = linear @ self.centroid
        return vertices.min(0), vertices.max(0), c

    @property
    def original(self):
        return self.area(self.width, self.height), self.width, self.height


def describe(g):
    xy = np.array([[p["x"], p["y"]] for p in g["parts"] if p["opacity"] >= 16], "i4")
    vertices = cv2.convexHull(xy).reshape(-1, 2).astype(float)
    return Shape(g["width"], g["height"], g["angle"], len(xy), vertices, xy.mean(0))


def metadata(shapes, frames):
    rows = []
    for shape, (x, y, w, h) in zip(shapes, frames, strict=True):
        c = shape.project(w, h)[2]
        rows.append([shape.area(w, h), (x + c[0]) / 256, (y + c[1]) / 256])
    return rows


def arrange(shapes, words, relation, seed, mode):
    axis, direction = axis_sign(relation)
    across = 1 - axis
    ratio, total, gap, cross, x, y = variables(words, seed, axis, mode)
    linear = 2 ** (max(-4.0, min(4.0, ratio)) * 0.5)
    targets = total * np.array([linear, 1.0]) / (1 + linear)
    original = np.array([[s.width, s.height] for s in shapes])
    scales = []
    # Keep a small subject visible and limit extreme extrapolation from the fit.
    for s, t in zip(shapes, targets, strict=True):
        a, w, h = s.original
        low, high, _ = s.project(w, h)
        size = max(1.0, max(high - low))
        scales.append(np.clip(t / math.sqrt(a), 44 / size, 206 / size))
    wh = original * np.array(scales)[:, None]
    bounds = np.array(
        [s.project(*map(round, dim)) for s, dim in zip(shapes, wh, strict=True)]
    )
    lo, hi, c = bounds.transpose(1, 0, 2)
    extent = np.maximum(c - lo, hi - c)
    separation = np.zeros(2)
    distance = np.clip(gap, 0.68, 1.85) * max(12.0, (hi - lo)[:, axis].mean())
    separation[axis] = direction * distance
    separation[across] = np.clip(256 * cross, -0.90 * distance, 0.90 * distance)
    # One common linear zoom, invariant to which side each subject occupies.
    span = np.maximum(extent.sum(0) + abs(separation), 2 * extent.max(0))
    zoom = min(1.0, 242 / max(span))
    wh = np.maximum(1, np.rint(wh * zoom)).astype(int)
    lo, hi, c = np.array(
        [s.project(*dim) for s, dim in zip(shapes, wh, strict=True)]
    ).transpose(1, 0, 2)
    midpoint = 256 * np.array([x, y])
    pos = np.rint(midpoint + np.array([[0.5], [-0.5]]) * separation * zoom - c)
    start = np.ceil(2 - (pos + lo).min(0))
    end = np.floor(253 - (pos + hi).max(0))
    # If extremely narrow shapes exhaust the margin, center the union.
    pos += np.where(start <= end, np.clip(0, start, end), np.rint(0.5 * (start + end)))
    return np.column_stack([pos.astype(int), wh]).tolist()


def place(groups, words, relation, seed, mode):
    if mode == "prior":
        from framing.scale import reframe

        reframe(groups, [radii()[w] for w in words], 1)
        return
    frames = arrange([describe(g) for g in groups], words, relation, seed, mode)
    for g, (x, y, w, h) in zip(groups, frames, strict=True):
        g.update(x=x, y=y, width=w, height=h)
