"""Experimental unweighted grammar induction for competing outline fragments.

See GRAMMAR_SEGMENTS.md. The demonstrations are automatic outlines. There
are no category names, coordinates or pixel values in a learned production.
"""

from collections import defaultdict
from dataclasses import dataclass

import cv2 as cv
import numpy as np


@dataclass(frozen=True)
class Production:
    pattern: tuple
    argument: int
    photos: int


def project(arguments, demonstration):
    """Programs are projections of a whole alternative path onto the output."""
    return {j for j, value in enumerate(arguments) if value == demonstration}


def learn(examples, minimum=3, *, fraction=1.0):
    """Intersect projections per image, then seek a consistent program.

    With fraction one this is a strict intersection over all demonstrations.
    In the noise control each photograph gets at most one vote per action.
    """
    if not 0.5 < fraction <= 1 or minimum < 1:
        raise ValueError("Require a strict majority and positive photo count")
    votes = defaultdict(dict)
    for photo, key, paths, chosen in examples:
        votes[key].setdefault(photo, {0, 1}).intersection_update(project(paths, chosen))
    rules = []
    for key, ballots in sorted(votes.items()):
        winners = []
        for action in (0, 1):
            count = sum(action in v for v in ballots.values())
            if count >= max(minimum, fraction * len(ballots)):
                winners.append(Production(key, action, count))
        if len(winners) == 1:
            rules.extend(winners)
    return tuple(rules)


def _pattern(a, b):
    # Indices describe inward then outward arguments. Relative tests provide
    # the connective between them. There is no marker for the prior location.
    return tuple(
        int(x)
        for x in np.digitize((a - b) / (a + b + 0.08), [-0.58, -0.22, 0.22, 0.58])
    )


def _fragments(gray, poly):
    """Measure translated paths in the local coordinate frame of each side."""
    span = np.ptp(poly, axis=0).min()
    if span < 8 or len(poly) < 3:
        return
    stride = np.clip(0.065 * span, 0.9, 3.0)
    edge = np.roll(poly, -1, axis=0) - poly
    lengths = np.linalg.norm(edge, axis=1)
    orientation = np.sign(cv.contourArea(poly.astype("f"), oriented=True))
    if not orientation:
        return
    normal = orientation * edge[:, ::-1] * [1, -1] / np.maximum(lengths[:, None], 0.01)
    # Nine independent samples on each boundary. Ignore image borders.
    loc = poly[:, None] + edge[:, None] * ((np.arange(9) + 0.5) / 9)[:, None]
    probes = np.arange(-3.5, 4, 1)
    xy = loc[:, :, None] + normal[:, None, None] * stride * probes[:, None]
    available = (np.minimum(xy, gray.shape[::-1] - xy) >= 0.5).all((1, 2, 3))
    usable = available & (lengths > max(3, 2.2 * stride))
    if not usable.any():
        return
    grid = (xy.reshape(-1, len(probes), 2) - 0.5).astype("f")
    z = (
        cv.remap(gray, grid, None, cv.INTER_LINEAR)
        .astype(float)
        .reshape(len(poly), 9, -1)
    )
    delta = np.diff(z, axis=-1)
    amp = np.abs(delta)
    flank = amp[:, :, :-2] + amp[:, :, 2:]
    across = amp[:, :, 1:-1]
    change = delta[:, :, 1:-1]
    tangent = np.abs(np.diff(z[:, :, 1:-1], axis=1)).mean(1)
    along = (tangent[:, 1:] + tangent[:, :-1]) * 0.5
    strength = across.mean(1)
    # Center contrast, persistence, contrast relative to adjacent parallel
    # paths, polarity consistency and change along the boundary.
    features = np.stack(
        [
            strength / 32,
            (across > 12).mean(1),
            (across / (flank + 8)).mean(1),
            abs(change.mean(1)) / (strength + 6),
            along / 32,
        ],
        -1,
    )
    return features, normal, stride, usable


def demonstrations(scenes):
    """Contrast each observed side with translated alternatives."""
    for photo, (gray, polys) in enumerate(scenes):
        for q in polys:
            fragments = _fragments(gray, np.asarray(q, float))
            if fragments is None:
                continue
            features, _, _, usable = fragments
            for side in features[usable]:
                for i, j in ((0, 2), (1, 2), (2, 3), (2, 4)):
                    yield photo, _pattern(side[i], side[j]), (i, j), 2


def choose(side, rules):
    """Reduce a competition around a fixed start, without revisiting a path."""
    remaining = set(range(5)) - {2}
    keep = 2
    trace = []
    while remaining:
        offers = []
        for alternative in sorted(remaining):
            i, j = sorted((keep, alternative))
            rule = rules.get(_pattern(side[i], side[j]))
            if rule:
                offers.append((rule.photos, -abs(i - j), i, j, rule))
        if not offers:
            break
        _, _, i, j, rule = max(offers)
        winner = (i, j)[rule.argument]
        remaining.discard(i)
        remaining.discard(j)
        trace.append((i, j, winner, rule.pattern))
        keep = winner
    return keep, trace


def refine(gray, poly, grammar, *, mode="grammar"):
    """Reconcile selected segments while preserving a simple vertex budget."""
    if mode not in {"grammar", "gradient", "reversed"}:
        raise ValueError(mode)
    q = np.asarray(poly, float)
    fragments = _fragments(gray, q)
    if fragments is None:
        return q, []
    features, normals, stride, usable = fragments
    rules = {
        r.pattern: Production(r.pattern, 1 - r.argument, r.photos)
        if mode == "reversed"
        else r
        for r in grammar
    }
    shifts = np.zeros(len(q))
    trace = []
    for j in np.flatnonzero(usable):
        if mode == "gradient":
            pick = int(np.argmax(features[j, :, 0] - 0.03 * abs(np.arange(5) - 2)))
            actions = []
        else:
            pick, actions = choose(features[j], rules)
        shifts[j] = (pick - 2) * stride
        trace.append((int(j), pick, actions))
    if not shifts.any():
        return q, trace
    # Both incident sides constrain the displacement at a shared vertex.
    # Regularization limits movement when adjacent sides are near parallel.
    mat = normals[:, :, None] * normals[:, None, :]
    delta = normals * shifts[:, None]
    change = np.linalg.solve(
        mat + np.roll(mat, 1, axis=0) + 0.35 * np.eye(2),
        (delta + np.roll(delta, 1, axis=0))[..., None],
    )[..., 0]
    revised = np.clip(q + change, 0, gray.shape[::-1])
    a, b = [cv.contourArea(z.astype("f"), oriented=True) for z in (q, revised)]
    if not 0.72 < b / a < 1.36 or np.any(
        np.linalg.norm(np.roll(revised, 1, 0) - revised, axis=1) < 0.4
    ):
        return q, trace
    return revised, trace
