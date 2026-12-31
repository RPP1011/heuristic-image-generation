"""Decide extent in uncropped RGB before any canonical sampling or registration."""

from dataclasses import dataclass

import cv2
import numpy as np

from seams.cut import evidence, links, segment


@dataclass
class Query:
    previous: np.ndarray
    xy: np.ndarray
    side: float
    weights: list
    field: np.ndarray
    center: np.ndarray
    language: np.ndarray
    lab: np.ndarray


def signed(region):
    return cv2.distanceTransform(
        region.astype("u1"), cv2.DIST_L2, 5
    ) - cv2.distanceTransform((~region).astype("u1"), cv2.DIST_L2, 5)


def query(rgb, initial, word, margin):
    inside = initial >= 0.5
    height, width = inside.shape
    x, y, w, h = cv2.boundingRect(inside.astype("u1"))
    center = np.float32([x + w / 2, y + h / 2])
    side = max(w, h, min(height, width) * 0.22)
    xy = (np.indices(inside.shape, "f")[::-1].transpose(1, 2, 0) + 0.5 - center) / side
    r = np.linalg.norm(xy, axis=2)
    d = signed(inside)

    def lift(a):
        return cv2.resize(
            a.astype("f") / 16, (width, height), interpolation=cv2.INTER_LINEAR
        )

    language = 0.39 * lift(word).clip(-2.6, 2.6) + 0.21 * lift(margin).clip(-2, 2)
    odds = evidence(rgb, initial, 2 * r)
    anchor = 0.82 * np.tanh(d / (1.6 + 0.072 * side))
    # Uncertain areas may grow across the original bounding rectangle.
    falloff = np.maximum(-d / side - 0.12, 0)
    field = anchor + 0.40 * odds + language + 0.10 - 4.0 * falloff
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype("f")
    return Query(inside, xy, side, links(rgb), field, center, language, lab)


def cut(q, adjustment=0.0):
    binary = segment(q.field + adjustment, q.weights)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype("u1"))
    attached = np.bincount(labels.ravel(), weights=q.previous.ravel(), minlength=n)
    keep = attached >= np.maximum(1, stats[:, 4] * 0.04)
    keep[0] = False
    mask = keep[labels]
    if mask.sum() < max(6, q.previous.sum() * 0.24) or mask.mean() > 0.93:
        return q.previous, True
    return mask, False


def witness(a, aflip, b, bflip, region, turn=False):
    xy = a.xy * np.float32([-1 if aflip else 1, 1])
    if turn:
        xy = xy[..., ::-1] * np.float32([1, -1])
    if bflip:
        xy = xy * np.float32([-1, 1])
    lookup = xy * b.side + b.center - 0.5
    # Outside an observation is unknown. Reaching the photo edge is not
    # evidence that a real object ends there.
    field = np.tanh(signed(region) / (1.6 + 0.065 * b.side))
    return cv2.remap(
        field, lookup, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
    )


def rank(q, mask, others):
    # Contrast on the actual cut, relative to local contrast across all sites.
    edge = []
    for axis in (0, 1):
        delta = np.linalg.norm(np.diff(q.lab, axis=axis), axis=2)
        touches = np.diff(mask, axis=axis)
        edge.extend(
            (delta[touches] / (delta[touches] + 12 + 0.5 * delta.mean())).tolist()
        )
    frame = mask[[0, -1]].sum() + mask[:, [0, -1]].sum()
    fraction = float(frame / max(1, len(edge) + frame))
    votes = [
        float((mask & (v > 0)).sum() / max(1, (mask | (v > 0)).sum())) for v in others
    ]
    features = [
        float(q.language[mask].mean()),
        float(np.mean(edge)) if edge else 0.0,
        fraction,
        float(np.mean(votes)),
        float(np.sqrt(mask.mean())),
    ]
    return features, float(np.dot(features, [0.55, 1.3, -2.6, 1.15, 0.42]))


def propose(queries, flips):
    independent = [cut(q) for q in queries]
    result = []
    for i, q in enumerate(queries):
        own, fallback = independent[i]
        masks = [q.previous, own]
        flags = [fallback]
        for turn in (True, False):
            support = [
                witness(q, flips[i], b, flips[j], independent[j][0], turn)
                for j, b in enumerate(queries)
                if j != i
            ]
            vote = np.mean(support, axis=0)
            mask, fb = cut(q, 1.12 * vote)
            masks.append(mask)
            flags.append(fb)
        features, score = rank(q, mask, support)
        result.append((np.stack(masks), [bool(f) for f in flags], features, score))
    return result
