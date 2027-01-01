"""Learn relative part geometry and use independent part votes to rank regions."""

from collections import defaultdict

import numpy as np

from . import label_rules


def relative(parent, child):
    """Center offset and log size ratios in the frame of the proposed whole."""
    wh = np.maximum(1, parent[..., 2:] - parent[..., :2])
    size = np.maximum(1, child[..., 2:] - child[..., :2])
    offset = (child[..., :2] - parent[..., :2] + (size - wh) / 2) / wh
    return np.concatenate([offset, np.log(size / wh)], axis=-1)


def learn(observations, minimum=6):
    """Aggregate within photographs before learning across photographs."""
    bag = defaultdict(lambda: defaultdict(list))
    for group, whole, part, parent, child in observations:
        bag[whole, part][group].append(relative(parent, child))
    rules = defaultdict(dict)
    for (whole, part), groups in sorted(bag.items()):
        if len(groups) < minimum:
            continue
        values = np.array([np.median(v, axis=0) for v in groups.values()])
        center = np.median(values, axis=0)
        scale = np.maximum(
            np.median(abs(values - center), axis=0) * 1.48, [0.08, 0.08, 0.24, 0.24]
        )
        rules[whole][part] = {
            "photos": len(groups),
            "center": center.tolist(),
            "scale": scale.tolist(),
        }
    return dict(rules)


def support(rects, indices, votes, rule):
    """A part cannot endorse its own region. No additional label is asserted."""
    children = np.flatnonzero(votes > 0)
    if not len(children) or not len(indices):
        return np.zeros(len(indices))
    v = relative(rects[indices, None], rects[None, children])
    distance = np.square((v - rule["center"]) / rule["scale"]).mean(axis=-1)
    weights = votes[children] * np.exp(-0.5 * distance)
    weights[indices[:, None] == children] = 0
    return weights.max(axis=1)


def rerank(rects, features, models, rules, names=None):
    """Keep a whole's own evidence and let its strongest measured part break ties."""
    cache = {}

    def scores(name):
        if name not in cache:
            cache[name] = label_rules.score(features, models[name])
        return cache[name]

    offers = {}
    for name in models if names is None else names:
        weights = scores(name)
        ids = np.flatnonzero(weights > 0)
        if not len(ids):
            continue
        boost = np.zeros(len(ids))
        for part, rule in rules.get(name, {}).items():
            if part in models:
                boost = np.maximum(boost, support(rects, ids, scores(part), rule))
        rank = weights[ids] * (1 + boost)
        best = int(rank.argmax())
        offers[name] = (int(ids[best]), float(rank[best]), float(boost[best]))
    return offers
