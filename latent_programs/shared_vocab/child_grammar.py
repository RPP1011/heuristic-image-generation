"""Learn short spatial productions for a missing face within an ordered outline.

The caller supplies candidate parents. There are no category templates, photo
IDs, examples or evaluation labels in a learned rule. See CHILD_GRAMMAR.md.
"""

from collections import defaultdict
from dataclasses import dataclass
from itertools import product

import cv2 as cv
import numpy as np


@dataclass(frozen=True)
class Rule:
    arity: int
    corners: tuple
    margins: tuple
    support: int


def project(parent, child):
    """Enumerate injective programs compatible with the observed corners."""
    if len(parent) < len(child) or len(parent) > 8 or len(child) != 4:
        return set()
    distance = np.linalg.norm(child[:, None] - parent[None, :], axis=2)
    scale = np.linalg.norm(np.ptp(parent, axis=0))
    if not scale or distance.min(1).max() > 0.23 * scale:
        return set()
    options = [
        np.flatnonzero(row <= row.min() + 0.025 * scale).tolist() for row in distance
    ]
    return {expr for expr in product(*options) if len(set(expr)) == len(expr)}


def _basis(q):
    return np.stack((np.roll(q, 1, 0) - q, np.roll(q, -1, 0) - q), axis=2)


def learn(pairs, minimum=3):
    """Find shared argument sequences and quantize local inset distances."""
    groups = defaultdict(list)
    for parent, child in pairs:
        groups[len(parent)].append(
            (np.asarray(parent, float), np.asarray(child, float))
        )
    result = {}
    for count, examples in sorted(groups.items()):
        if len(examples) < minimum:
            continue
        shared = set.intersection(*(project(p, c) for p, c in examples))
        if len(shared) != 1:
            continue
        expr = shared.pop()
        distances = []
        for parent, child in examples:
            face = parent[list(expr)]
            basis = _basis(face)
            if np.min(np.abs(np.linalg.det(basis))) < 1e-6:
                break
            distances.append(np.linalg.solve(basis, (child - face)[..., None])[..., 0])
        if len(distances) != len(examples):
            continue
        margin = np.median(distances, axis=0)
        if np.any(abs(margin) > 0.25):
            continue
        code = tuple(np.rint(margin.ravel() * 256).astype(int).tolist())
        result[count] = Rule(count, expr, code, len(examples))
    return result


def _evidence(gray, q):
    """Return per-side continuity and contrast along the proposed inset."""
    edge = np.roll(q, -1, axis=0) - q
    lengths = np.linalg.norm(edge, axis=1)
    n = edge[:, ::-1] * [1, -1] / np.maximum(lengths[:, None], 0.01)
    locations = q[:, None] + edge[:, None] * np.linspace(0.1, 0.9, 21)[:, None]
    radius = np.clip(np.min(lengths) * 0.045, 0.7, 2.0)
    paths = (
        locations[:, :, None]
        + radius * n[:, None, None] * np.array([-1.0, 1.0])[:, None]
    )
    grid = (paths.reshape(-1, 2, 2) - 0.5).astype("f")
    sample = cv.remap(gray, grid, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    diff = np.diff(sample.astype(float), axis=1).reshape(len(q), -1)
    return np.abs(np.clip(diff / 32, -1, 1).mean(1))


def construct(parent, rules, gray=None, *, verify=False):
    """Construct one face. Optionally re-evaluate four opposing edge pairs."""
    parent = np.asarray(parent, float)
    rule = rules.get(len(parent))
    if not rule:
        return None
    face = parent[list(rule.corners)]
    if not cv.isContourConvex(face.astype("f")) or np.ptp(face, axis=0).min() < 5:
        return None
    margin = np.asarray(rule.margins).reshape(4, 2) / 256
    basis = _basis(face)

    def apply(m):
        return face + (basis @ m[..., None])[..., 0]

    q = apply(margin)
    if gray is None:
        if verify:
            raise ValueError("Verification requires grayscale image evidence")
        return q
    # Search the same local arguments at three distances. A side moves as
    # a unit. Adjacent sides share corners, so recheck all four afterwards.
    if verify:
        for edge in range(4):
            choices = []
            for k in (0, -1, 1):
                test = margin.copy()
                test[edge, 0] += k / 32
                test[(edge + 1) % 4, 1] += k / 32
                candidate = apply(test)
                scores = _evidence(gray, candidate)
                choices.append((scores[edge] - 0.05 * abs(k), test))
            margin = max(choices, key=lambda v: v[0])[1]
        q = apply(margin)
        votes = _evidence(gray, q)
        if min(votes) < 0.13 or np.median(votes) < 0.33:
            return None
    if not cv.isContourConvex(q.astype("f")) or np.any(
        np.minimum(q, gray.shape[::-1] - q) < 0
    ):
        return None
    return q


def attach(rows, gray, grammar, *, verify=True):
    """Append missing display children with explicit bindings. Never add a parent."""
    have = {a.get("parent") for a, q, t in rows if a.get("role") == "display"}
    result = rows.copy()
    for j, (a, q, _) in enumerate(rows):
        if j in have or a.get("role") not in ("tv", "laptop") or len(result) >= 96:
            continue
        face = construct(q, grammar, gray, verify=verify)
        if face is not None:
            result.append(
                (
                    {"role": "display", "form": "panel", "parent": j},
                    face,
                    "projected display corners",
                )
            )
    return result


def border(g, q):
    """Look for a return edge of matching polarity on three or more sides."""
    q = np.asarray(q, float)
    if q.shape != (4, 2) or not cv.isContourConvex(q.astype("f")):
        return 0.0, 0.0
    edge = np.roll(q, -1, axis=0) - q
    lengths = np.linalg.norm(edge, axis=1)
    n = edge[:, ::-1] * [1, -1] / np.maximum(lengths[:, None], 0.01)
    n *= np.sign(cv.contourArea(q.astype("f"), oriented=True))
    locations = q[:, None] + edge[:, None] * np.linspace(0.1, 0.9, 21)[:, None]
    radius = np.clip(np.min(lengths) * 0.06, 1, 4)
    offsets = np.arange(-3, 3.1, 0.25)
    paths = locations[:, :, None] + radius * n[:, None, None] * offsets[:, None]
    grid = (paths.reshape(-1, len(offsets), 2) - 0.5).astype("f")
    sample = (
        cv.remap(g, grid, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
        .reshape(4, 21, -1)
        .astype(float)
    )
    delta = sample[:, :, 4:] - sample[:, :, :-4]
    support = np.clip(delta / 32, -1, 1).mean(1)
    pairs = np.minimum(support[:, :, None], -support[:, None, :])

    i, j = np.indices(pairs.shape[1:])
    eligible = (i <= 12) & (j >= 8) & (j - i >= 4) & (j - i <= 11)
    similar = np.stack(
        [
            z[:, eligible].max(1)
            for z in (pairs, np.minimum(-support[:, :, None], support[:, None, :]))
        ]
    )
    aspect = (lengths[0] + lengths[2]) / (lengths[1] + lengths[3])
    return float(aspect), float(max(np.sort(y)[1] for y in similar))


def limits(examples):
    """Use observed aspect range and median border continuity as a conservative gate."""
    features = np.array([border(g, child) for g, child in examples])
    if len(features) == 0:
        raise ValueError("Supply display examples for calibration")
    return (
        float(features[:, 0].min()),
        float(features[:, 0].max()),
        float(np.median(features[:, 1])),
    )


def proposal(gray, frame, rules, gate):
    """Screen candidate on an independently measured untyped frame."""
    aspect, score = border(gray, frame)
    lo, hi, minimum = gate
    if not lo <= aspect <= hi or score < minimum:
        return None
    return construct(frame, rules, gray, verify=True)
