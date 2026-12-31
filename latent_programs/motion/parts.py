"""Stable node IDs and local similarity transport given observed RGB frames."""

import numpy as np

from branches.tree import at_area, index, merge_edges

from .cohesion import POINTS, U, V, evidence, measure, pair
from .forecast import norm


def hierarchy(cost):
    tree = merge_edges(len(POINTS), U, V, cost)
    parents, areas = index(tree)
    # Select one ancestor per leaf. Collect descendants once per selected node.
    members = [[i] for i in range(1024)]
    for a, b in tree:
        members.append(members[a] + members[b])
    nodes = np.array([at_area(parents, areas, i, 9) for i in range(1024)])
    return tree, nodes, [members[n] for n in nodes]


def neighborhoods(groups):
    indices = np.zeros((1024, 16), int)
    present = np.zeros_like(indices, bool)
    for i, ids in enumerate(groups):
        if len(ids) > 16:
            ids = np.array(ids)[
                np.argsort(norm(POINTS[ids] - POINTS[i]), kind="stable")[:16]
            ]
        indices[i, : len(ids)] = ids
        present[i, : len(ids)] = True
    return indices, present


def square():
    return neighborhoods(
        [
            [
                32 * j + i
                for j in range(max(y - 1, 0), min(32, y + 2))
                for i in range(max(x - 1, 0), min(32, x + 2))
            ]
            for y in range(32)
            for x in range(32)
        ]
    )


def discover(previous, start, prob):
    state, c, d = evidence(start, pair(start, previous))
    return {
        k: hierarchy(cost)
        for k, cost in {
            "color": c / 10,
            "fixed": c / 10 + d,
            "learned": prob[state].astype(float) / 255,
        }.items()
    }


def shared(xy, v, e, neighborhood):
    # Infer a translation, scale and in-plane rotation for each support.
    ix, mask = neighborhood
    w = mask / (1 + (e[ix] / 0.75) ** 2)
    w /= np.maximum(1e-10, w.sum(1, keepdims=True))
    offset = xy[ix] - xy[:, None]
    vel = v[ix]

    def avg(a):
        return (w[..., None] * a).sum(1)

    center = avg(offset)
    mean = avg(vel)
    u = offset - center[:, None]
    variance = (w * (u**2).sum(-1)).sum(1) + 4
    # Least squares estimate of velocity as a complex linear map on points.
    scale = (w * (u * vel).sum(-1)).sum(1) / variance
    twist = (w * (u[..., 0] * vel[..., 1] - u[..., 1] * vel[..., 0])).sum(1) / variance
    correction = scale[:, None] * center + twist[:, None] * center[:, ::-1] * [-1, 1]
    implied = mean - correction
    # Trust cycle-consistent individual tracks, borrow motion for unreliable ones.
    trust = 0.85 / (1 + (e / 0.75) ** 2)
    blended = trust[:, None] * v + (1 - trust[:, None]) * implied
    return np.rint(blended * 4).clip(-128, 127) / 4


def track(frames, prob):
    trees = discover(frames[0], frames[1], prob)
    groups = {
        "square": square(),
        **{k: neighborhoods(members) for k, (_, _, members) in trees.items()},
    }
    paths = {k: [POINTS.copy()] for k in ("individual", *groups)}
    for i in range(1, len(frames) - 1):
        fields = pair(frames[i], frames[i + 1])
        for k, steps in paths.items():
            x = steps[-1]
            v, e = measure(fields, x)
            shift = v if k == "individual" else shared(x, v, e, groups[k])
            steps.append(x + shift)
    return {k: np.stack(steps) for k, steps in paths.items()}, trees
