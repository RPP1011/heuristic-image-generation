"""Use path-to-pixel affinities to decide which regions follow a gesture."""

import json
from functools import lru_cache

import cv2
import numpy as np

from contours.support import estimate, path_shape, trace

from .data import OUT
from .features import describe, pair_features, response

METHODS = ["prior", "no_affinity", "endpoint", "reversed", "full"]


@lru_cache(maxsize=1)
def model():
    return json.loads((OUT / "weights.json").read_text())


def candidates(image, center, radii, dist, initial):
    # Competing RGB partition from a larger initial support. Keep
    # disconnected fragments as candidates, unlike the original fit.
    h, w = image.shape[:2]
    initial_radius = max(0.064 * min(h, w), 2.0)
    delta = np.indices((h, w))[::-1].transpose(1, 2, 0) - center
    r = np.linalg.norm(delta / (radii * 1.15 + initial_radius), axis=2)
    seeds = np.where((r < 1.2) | (initial > 0.6), cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(
        "uint8"
    )
    seeds[(r > 2.25) | (dist > 3.4)] = cv2.GC_BGD
    seeds[[0, -1]] = seeds[:, [0, -1]] = cv2.GC_BGD
    seeds[r < 0.14] = cv2.GC_FGD
    if (seeds == cv2.GC_BGD).sum() < 6 or (seeds == cv2.GC_FGD).sum() < 2:
        return initial, r
    cv2.setRNGSeed(449)
    bg, fg = np.zeros((2, 1, 65))
    cv2.grabCut(image, seeds, None, bg, fg, 2, cv2.GC_INIT_WITH_MASK)
    region = (seeds & 1).astype("f")
    if region.sum() < 0.32 * np.prod(radii):
        return initial, r
    return cv2.GaussianBlur(region, (0, 0), 0.85), r


def maps(field, points, weights, dist):
    h, w = dist.shape
    # Probe six times on the stroke, preserving traversal order.
    probe = points[np.searchsorted(weights.cumsum(), (np.arange(6) + 0.5) / 6)]
    anchors = (probe * [w, h]).astype("i4")
    ys, xs = np.mgrid[0:h:4, 0:w:4]
    grid = np.column_stack([xs.ravel(), ys.ravel()]).astype("i4")
    a = np.repeat(anchors, len(grid), axis=0)
    b = np.tile(grid, (len(anchors), 1))
    features = pair_features(field, a, b)
    result = {}
    for name, data in model().items():
        votes = response(features, data).reshape(len(anchors), -1)
        # Require corroboration from more than one part of the path.
        score = np.sort(votes, axis=0)[-3:].mean(0).reshape(xs.shape)
        q = cv2.remap(
            score,
            np.indices(dist.shape, dtype="f")[::-1].transpose(1, 2, 0).copy() / 4,
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        ref = q[dist > 1.55]
        if len(ref) < 10:
            ref = q
        lo = np.median(ref)
        hi = np.median(q[dist < 0.65])
        result[name] = ((q - 0.55 * lo - 0.45 * hi) / max(0.5, q.std())).clip(-2, 2)
    return result


def diffuse(image, field):
    # Edge-sensitive relaxation on the image grid. Hold the local evidence
    # fixed and discourage neighboring sites of similar color from separating.
    rgb = cv2.GaussianBlur(image.astype("f"), (3, 3), 0.85)
    links = []
    total = np.ones_like(field)
    for axis in [0, 1]:
        for step in [-1, 1]:
            delta = rgb - np.roll(rgb, step, axis)
            weight = 1.65 / (1 + (delta * delta).sum(2) / 640)
            if axis == 0:
                weight[0 if step == 1 else -1] = 0
            else:
                weight[:, 0 if step == 1 else -1] = 0
            total += weight
            links.append((weight, step, axis))
    out = field
    for _ in range(6):
        out = (field + sum(w * np.roll(out, k, i) for w, k, i in links)) / total
    return out


def propose(image, event, field=None, all_methods=False):
    if field is None:
        field = describe(image)
    points, weights = trace(event, "fit")
    center, radii, dist, path = path_shape(points, weights, image.shape[:2])
    prior = estimate(image, event)
    broad, r = candidates(image, center, radii, dist, prior)
    evidence = maps(field, points, weights, dist)
    # A shared logit for two image partitions, the stroke and distance.
    common = 1.55 * prior + 1.42 * broad + 0.58 * path - 1.3 - 0.53 * r

    def apply(change):
        logit = diffuse(image, (common + 0.84 * change).astype("f"))
        logit[dist < 0.2] = 1.0
        soft = np.clip(0.5 + 1.3 * logit, 0, 1)
        # Reject isolated distant matches but permit disconnected parts
        # near the pointer and contours with evidence in both partitions.
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            (soft >= 0.5).astype("uint8")
        )
        retain = np.zeros(count, bool)
        retain[labels[(dist < 1.25) | (prior > 0.7)]] = True
        retain |= stats[:, 4] > max(15, 0.22 * np.prod(radii))
        retain[0] = False
        keep = cv2.dilate(retain[labels].astype("uint8"), np.ones((3, 3), "uint8"))
        return soft * keep

    primary = apply(evidence["full"])
    if all_methods:
        return [
            prior,
            apply(0),
            apply(evidence["endpoint"]),
            apply(-evidence["full"]),
            primary,
        ]
    return primary
