"""Track a fixed RGB click with flow, global template matches and path search.

The first observed frame lies before the click. The remaining six lie after
it. Search the two directions independently, always retaining the original
template through occlusion. Each node has one best incoming edge.
"""

import cv2
import numpy as np

from .crossing import TIMES
from .match import displacement

_AXIS = np.array([-4, -2, 0, 2, 4], np.float32)
_OFFSETS = np.stack(np.meshgrid(_AXIS, _AXIS), -1).reshape(-1, 2)
_WEIGHT = np.exp(-np.sum(_OFFSETS**2, axis=1) / 11)
_WEIGHT /= _WEIGHT.sum()
_KIND = ("flow", "velocity", "template")


def _sample(image, xy):
    return cv2.remap(
        image,
        xy.astype("f"),
        None,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _patch(rgb, points):
    return _sample(rgb, points[:, None] + _OFFSETS)


def _distance(a, b):
    # Limit the influence of background pixels and highlights.
    delta = a - b
    shift = np.sum(delta * _WEIGHT[:, None], axis=-2, keepdims=True)
    raw = np.minimum(np.abs(delta), 65)
    relative = np.minimum(np.abs(delta - shift), 55)
    return np.sum((0.62 * raw + 0.38 * relative).mean(-1) * _WEIGHT, axis=-1)


def _proposals(padded, template):
    score = cv2.matchTemplate(padded, template, cv2.TM_SQDIFF)
    minima = score == cv2.erode(score, np.ones((7, 7), np.uint8))
    pixels = np.flatnonzero(minima)
    cost = score.ravel()[pixels]
    ids = pixels[np.argpartition(cost, min(11, len(cost) - 1))[:12]]
    return np.column_stack([ids % 128, ids // 128]).astype(float)


def _prune(points, costs):
    # Diversity among predictions matters when an object becomes hidden.
    chosen = []
    bins = set()
    for i in np.argsort(costs, kind="stable"):
        cell = tuple(np.floor(points[i] / 2).astype(int))
        if cell not in bins:
            bins.add(cell)
            chosen.append(i)
            if len(chosen) == 12:
                break
    return np.asarray(chosen)


def _step(rgb, padded, flow, prev, anchor, template, dt):
    points, patches, velocity, costs = prev
    delta = _sample(flow, points[None])[0]
    predicted = points + delta
    inertia = points + velocity * dt
    keep = _prune(predicted, costs)
    best = keep[:3]
    peaks = _proposals(padded, template)
    candidates = np.vstack([predicted[keep], inertia[best], peaks]).clip(0, 127)
    kind = np.repeat(np.arange(3), [len(keep), len(best), len(peaks)])
    patches_new = _patch(rgb, candidates)
    original = _distance(patches_new, anchor)
    local = _distance(patches_new[None], patches[:, None])
    # A saturated penalty permits re-acquisition far from a failed track.
    miss = np.linalg.norm(predicted[:, None] - candidates[None], axis=-1)
    lag = np.linalg.norm(inertia[:, None] - candidates[None], axis=-1)
    motion = 22 * miss / (miss + 5) + 5 * lag / (lag + 6)
    total = costs[:, None] + motion + 0.45 * local + 0.72 * original
    parent = total.argmin(axis=0)
    idx = (parent, np.arange(len(candidates)))
    new_velocity = (candidates - points[parent]) / dt
    state = candidates, patches_new, new_velocity, total[idx]
    record = (parent, kind, original, local[idx], motion[idx], miss[idx])
    return state, record


def _path(rgb, padded, fields, click, details):
    result = np.tile(click, (8, 1))
    trace = [None] * 8
    anchor = _patch(rgb[1], click[None])
    template = cv2.getRectSubPix(padded[1], (9, 9), tuple(click + 4))
    for route in ([0], range(2, 8)):
        state = click[None], anchor, np.zeros((1, 2)), np.zeros(1)
        history = []
        previous = 1
        for j in route:
            dt = TIMES[j] - TIMES[previous]
            state, record = _step(
                rgb[j], padded[j], fields[j], state, anchor, template, dt
            )
            history.append((j, state[0], record))
            previous = j
        i = int(state[-1].argmin())
        for j, points, record in reversed(history):
            parent, kind, original, local, motion, miss = record
            result[j] = points[i]
            if details:
                trace[j] = {
                    "proposal": _KIND[kind[i]],
                    "anchor_error": float(original[i]),
                    "step_error": float(local[i]),
                    "motion_penalty": float(motion[i]),
                    "flow_miss_px": float(miss[i]),
                }
            i = int(parent[i])
    return result, trace


def track(images, clicks, return_details=False):
    """Return N x 8 x 2 source xy positions for N clicks at source index 1.

    Optional traces list the winning proposal and cost terms for each step.
    All observations participate in path selection. Coordinates are predictions
    even if a click is hidden. This is an offline tracker, with no visibility
    decision or camera input.
    """
    images = np.asarray(images)
    clicks = np.asarray(clicks, float)
    if images.dtype != np.uint8 or images.shape != (8, 128, 128, 3):
        raise ValueError("expected eight 128 x 128 RGB byte frames")
    if (
        clicks.ndim != 2
        or clicks.shape[1] != 2
        or not np.all((clicks >= 0) & (clicks < 128))
    ):
        raise ValueError("expected finite N x 2 image coordinates")
    rgb = np.stack([cv2.GaussianBlur(f, (5, 5), 0.85) for f in images]).astype("f")
    padded = [cv2.copyMakeBorder(f, 4, 4, 4, 4, cv2.BORDER_REPLICATE) for f in rgb]
    fields = {
        j: -displacement(images[j], images[j - 1 if j else 1])
        for j in (0, *range(2, 8))
    }
    positions = np.empty((len(clicks), 8, 2))
    details = []
    for i, click in enumerate(clicks):
        positions[i], trace = _path(rgb, padded, fields, click, return_details)
        if return_details:
            details.append(trace)
    return (positions, details) if return_details else positions
