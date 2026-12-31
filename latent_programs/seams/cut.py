"""Binary contour fit from a pointer, RGB and frozen motion and timing models."""

import cv2
import maxflow
import numpy as np
from scipy.ndimage import gaussian_filter

from affinity.features import describe
from affinity.support import propose
from contours.support import path_shape, trace

METHODS = ["stroke", "affinity", "flat", "shifted", "no_color", "registered"]


def evidence(image, seed, radius):
    # Estimate soft counts on a common Lab histogram. Use only this photo.
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype("f")
    smooth = cv2.GaussianBlur(lab, (3, 3), 0.7)
    light, a, b = smooth.transpose(2, 0, 1)
    bins = (light / 16, (a - 128) / 9 + 8, (b - 128) / 9 + 8)
    index = np.ravel_multi_index(
        tuple(np.clip(v, 0, 15).astype(int) for v in bins), (16,) * 3
    )

    def distribution(w):
        hist = np.bincount(index.ravel(), weights=w.ravel(), minlength=4096)
        density = gaussian_filter(hist.reshape((16,) * 3), 0.8)
        return density.ravel()[index] / max(1, hist.sum())

    fg = distribution(seed**2)
    bg = distribution((1 - seed) ** 2 * (0.3 + 0.7 * np.exp(-0.25 * radius**2)))
    odds = np.log((fg + 0.00015) / (bg + 0.00015)).clip(-3.5, 3.5)
    return odds


def links(image):
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype("f")
    lab[:, :, 1:] *= 1.6
    fine = cv2.GaussianBlur(lab, (3, 3), 0.60)
    coarse = cv2.GaussianBlur(lab, (0, 0), 1.65)
    result = []
    for axis in (0, 1):

        def delta(v, axis=axis):
            d = v - np.roll(v, -1, axis=axis)
            return np.sum(d * d, axis=2)

        d = delta(fine) + 1.35 * delta(coarse)
        # Set a floor so a textured surface is not always split.
        result.append((0.26 + 5.8 / (1 + d / (105 + 0.28 * d.mean()))).astype("d"))
    return result


def segment(score, weights):
    n = score.size
    graph = maxflow.GraphFloat(n, 2 * n)
    ids = graph.add_grid_nodes(score.shape)
    for axis, field in enumerate(weights):
        structure = np.zeros((3, 3))
        structure[2 - axis, 1 + axis] = 1
        graph.add_grid_edges(ids, field, structure=structure, symmetric=True)
    graph.add_grid_tedges(ids, np.maximum(0, score), np.maximum(0, -score))
    graph.maxflow()
    return ~graph.get_grid_segments(ids)


def refine(seed, radius, colors, weights):
    # Softly prefer the previous estimate while permitting a change of topology.
    spatial = 1.42 * (cv2.GaussianBlur(seed, (0, 0), 1.4) - 0.5)
    spatial += 0.44 * np.clip(1.17 - radius, -2.2, 1) + 0.095
    score = spatial + 0.40 * colors
    rim = np.zeros_like(seed)
    rim[[0, -1]] = rim[:, [0, -1]] = 1
    score -= 1.85 * rim
    # The highest-confidence parts of the old support must survive.
    core = (radius < 0.2) & (seed >= 0.5)
    anchor = np.unravel_index(np.argmax(seed - 0.085 * radius), seed.shape)
    core[anchor] = True
    score[core] = 48
    score[(radius > 3.3) & (seed < 0.20) & ~core] = -48
    # Keep disconnected pieces if they were plausibly part of the object.
    cut = segment(score, weights)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cut.astype("uint8"))
    keep = np.zeros(n, bool)
    keep[labels[core]] = True
    touched = np.bincount(labels.ravel(), weights=(seed > 0.5).ravel(), minlength=n)
    keep |= touched >= np.maximum(3, stats[:, 4] * 0.12)
    keep[0] = False
    binary = keep[labels].astype("f")
    # At this sigma even one isolated pixel retains a majority at its center.
    return cv2.GaussianBlur(binary, (3, 3), 0.49)


def predict(image, event, field=None, *, controls=False):
    points, w = trace(event, "fit")
    _, _, radius, path = path_shape(points, w, image.shape[:2])
    records = propose(
        image, event, field if field is not None else describe(image), all_methods=True
    )
    stroke, seed = records[0], records[-1]
    weights = links(image)
    color = evidence(image, seed, radius)
    full = refine(seed, radius, color, weights)
    fallback = np.array_equal(path, stroke)
    if not controls:
        return full
    flat = [np.full_like(x, x.mean()) for x in weights]
    offset = tuple(i // 2 for i in seed.shape)
    shifted = [np.roll(x, offset, (0, 1)) for x in weights]
    return [
        stroke,
        seed,
        refine(seed, radius, color, flat),
        refine(seed, radius, color, shifted),
        refine(seed, radius, 0, weights),
        full,
    ], fallback
