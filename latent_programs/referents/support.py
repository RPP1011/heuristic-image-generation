"""Support and source reliability from RGB, pointed words and other scenes."""

from functools import lru_cache

import cv2
import numpy as np

from affinity.support import propose
from contours.support import path_shape, trace
from seams.cut import evidence, links, refine

from .data import OUT
from .memory import index, prior, rule, summarize

METHODS = ["previous", "scale", "no_competitors", "no_appearance", "other_word", "full"]


@lru_cache(maxsize=2)
def memory(phase):
    with np.load(OUT / (phase + "-evidence.npz")) as data:
        return dict(data)


def shifted(totals, w):
    order = sorted(totals)
    return totals[order[(order.index(w) + 1) % len(order)]]


def competition(other, center, shape, axes):
    h, w = shape
    field = np.zeros(shape, "f")
    for x, y, strength in other:
        xy = np.array([x * w, y * h]) - 0.5
        separation = np.linalg.norm((xy - center) / axes)
        if separation < 0.8:
            continue
        field[int(y * h), int(x * w)] += strength * min(1, separation - 0.8)
    sigma = 0.09 * min(h, w)
    smooth = cv2.GaussianBlur(field, (0, 0), sigma)
    return np.minimum(1, smooth * (2 * np.pi * sigma**2))


def color_map(indices, odds):
    lab, texture, saturation = (p[j] for j, p in zip(indices, odds, strict=True))
    response = 0.67 * lab + 0.48 * texture + 0.37 * saturation
    # A uniformly common color is weak evidence about location.
    return (response - 0.7 * response.mean()).clip(-2, 2)


def predict(
    image,
    event,
    cue,
    phase,
    field=None,
    *,
    training=False,
    controls=False,
    structure=None,
    constrain=None,
):
    word = event[0]
    totals = memory(phase)
    features, other = cue
    indices = index(image)
    total = totals[word]
    if training:
        assert not controls
        own = summarize(indices, event, features @ rule())
        total = total - own
    points, w = trace(event, "fit")
    center, axes, radius, _ = path_shape(points, w, image.shape[:2])
    seed = propose(image, event, field)
    edges = links(image)
    local = evidence(image, seed, radius)
    rivals = competition(other, center, seed.shape, axes)

    def adjust(stats):
        size, odds = prior(stats)
        scale = scale_factor(size, stats[0])
        return radius / scale, color_map(indices, odds)

    def cut(r, a=0.0, c=0.0):
        return refine(seed, r, local + 1.36 * a - 1.85 * c, edges)

    r, app = adjust(total)
    if structure is not None:
        assert not controls
        unary = local + 1.36 * app - 1.85 * rivals
        if constrain is not None:
            return constrain(seed, r, unary, structure[-1], edges)
        return [
            refine(seed, r, unary + term, edges)
            for term in ([0] if not training else []) + list(structure)
        ]
    full = cut(r, app, rivals)
    if controls:
        s, alt = adjust(shifted(totals, word))
        return [
            cut(radius),
            cut(r),
            cut(r, app),
            cut(r, 0, rivals),
            cut(s, alt, rivals),
            full,
        ]
    contrast = np.sum(full * app) / max(full.sum(), 1) - app.mean()
    mismatch = abs(own[2] / own[1] - total[2] / total[1]) if training else None
    return full, float(contrast), None if mismatch is None else float(mismatch)


def scale_factor(log_scale, count):
    # A gesture with rms radius about a sixth of the short side is neutral.
    deviation = (log_scale + 1.60) * count / (count + 6)
    return np.exp(np.clip(1.75 * deviation, -0.64, 0.46))
