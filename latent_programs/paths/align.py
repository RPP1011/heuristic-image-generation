"""Choose a reference symmetrically. Require agreement in both directions."""

from itertools import permutations

import cv2
import numpy as np

from constellations.match import descriptor
from contours.fit import XY
from elastic.fit import align, constrain
from transport.features import GRID, SIDE, STEP
from transport.match import field
from transport.register import warp

from .matcher import solve


def observations(group):
    data = []
    for view, flipped in group:
        sl = slice(None, None, -1 if flipped else 1)
        rgb = cv2.resize(view.rgb[:, sl], (SIDE, SIDE), interpolation=cv2.INTER_AREA)
        sdf = cv2.resize(view.sdf[:, sl], (16, 16), interpolation=cv2.INTER_AREA)
        data.append((descriptor(rgb), np.clip(0.5 + sdf / 8, 0, 1)))
    return data


def agreement(a, b, fwd, back):
    (_, left, _), mask = a
    (_, right, _), other = b
    coords = (field(GRID) + fwd + 0.5) / STEP - 0.5
    inv = warp(back, coords)
    reverse = np.linalg.norm(fwd + inv, axis=-1)
    valid = ((coords >= 0) & (coords <= 15)).all(-1)
    inside = warp(other, coords) * valid
    overlap = mask * inside
    silhouette = 2 * overlap.sum() / max(0.5, mask.sum() + other.sum())
    # Nearest-site similarity, including the learned video features.
    x, y = np.rint(coords).astype(int).clip(0, 15).transpose(2, 0, 1)
    sim = (left * right[(16 * y + x).ravel()]).sum(1).reshape(16, 16)
    strength = np.exp(-0.5 * (reverse / 10) ** 2) * np.clip((sim + 0.1) / 0.55, 0, 1)
    belief = np.sqrt(inside) * strength
    consistent = (overlap * strength).sum() / max(0.5, mask.sum())
    return [float(silhouette), float(consistent)], belief


def measure(group):
    parts = observations(group)
    moves = {
        (i, j): solve(parts[i][0], parts[j][0]) for i, j in permutations(range(3), 2)
    }
    support = {}
    matrix = np.zeros((3, 3, 2))
    for (i, j), forward in moves.items():
        v, s = agreement(parts[i], parts[j], forward, moves[j, i])
        matrix[i, j] = v
        support[i, j] = s
    costs = (matrix + matrix.transpose(1, 0, 2)) @ np.array([0.35, 0.65])
    score = costs.sum(1) / 4
    indices = sorted(range(3), key=lambda i: (-score[i], int(group[i][0].uid)))
    order = indices[0]
    # A group may have been serialized with its winning observation already first.
    offsets = [np.zeros_like(XY)]
    for j in indices[1:]:
        move = moves[order, j]
        delta = move * (0.30 + 0.70 * support[order, j][..., None])
        delta *= np.minimum(
            1, 25 / np.maximum(0.01, np.linalg.norm(delta, axis=2, keepdims=True))
        )
        offsets.append(
            cv2.resize(delta, (192, 192), interpolation=cv2.INTER_LINEAR) * 1.5
        )
    raw = np.stack(offsets)
    raw -= np.einsum("i,ihwc->hwc", [0.58, 0.25, 0.17], raw).astype("f")
    nodes, displacements = constrain(raw)
    data = {"order": indices, "scores": score.tolist(), "agreement": matrix.tolist()}
    return indices, displacements, nodes, data


def registered(group):
    indices, moves, _, _ = measure(group)
    assert indices == [0, 1, 2]
    return align(group, moves, None)
