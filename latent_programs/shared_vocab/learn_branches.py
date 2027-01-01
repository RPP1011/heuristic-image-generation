"""Distill an automatic RGB detector into a per-role program of axis-aligned tests.

Fitting uses only candidate measurements, row indices of weak positives and
their source groups. The serialized program needs only NumPy to evaluate.
"""

import numpy as np


def _tree(tree, j=0):
    if tree.children_left[j] < 0:
        return round(float(tree.value[j, 0, 1] / tree.value[j, 0].sum()), 6)
    return [
        int(tree.feature[j]),
        float(tree.threshold[j]),
        _tree(tree, tree.children_left[j]),
        _tree(tree, tree.children_right[j]),
    ]


def learn(x, positive, groups, *, seed=123):
    """Fit one role with random negatives, then include hard negatives.

    Supply training rows only. The same candidate can support several roles
    when this is called once per role. Require three distinct photographs.
    """
    from sklearn.ensemble import ExtraTreesClassifier

    x = np.asarray(x, dtype="f")
    groups = np.asarray(groups)
    pos = np.unique(np.asarray(positive, dtype=int))
    if x.ndim != 2 or groups.shape != (len(x),) or not x.shape[1]:
        raise ValueError("Expected measurements with one group per row")
    if len(pos) and (pos[0] < 0 or pos[-1] >= len(x)):
        raise ValueError("Positive index out of range")
    if len(np.unique(groups[pos])) < 3 or len(pos) == len(x):
        return []
    rng = np.random.default_rng(seed)

    def sample(limit):
        return np.setdiff1d(rng.choice(len(x), min(limit, len(x)), replace=False), pos)

    def train(negative, count):
        indices = np.r_[pos, negative]
        model = ExtraTreesClassifier(
            n_estimators=count,
            max_features=0.32,
            min_samples_leaf=2,
            max_depth=10,
            random_state=12,
            n_jobs=1,
        )
        return model.fit(x[indices], np.arange(len(indices)) < len(pos))

    neg = sample(18000)
    if not len(neg):
        return []
    model = train(neg, 10)
    candidates = sample(80000)
    false = model.predict_proba(x[candidates])[:, 1]
    hard = candidates[np.argsort(-false, kind="stable")[:1200]]
    model = train(np.union1d(neg, hard), 24)
    return [_tree(item.tree_) for item in model.estimators_]
