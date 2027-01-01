"""Discover signed threshold votes over the same primitives as label_rules."""

import numpy as np


def discover(features, positive, groups, *, minimum=3, rounds=24):
    """Reweight observed mistakes after each vote, keeping a short explicit program."""
    names = list(features)
    x = np.array(list(features.values()), dtype=np.float32).T
    y = np.where(positive, 1.0, -1.0)
    groups = np.asarray(groups)
    if x.shape != (len(y), len(names)) or groups.shape != y.shape:
        raise ValueError("Wrong feature count")
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite measurements")
    support = len(np.unique(groups[y > 0]))
    tests = []
    model = {"positive_photos": support, "tests": tests}
    if support < minimum or not (y < 0).any():
        return model
    order = np.argsort(x, axis=0)
    sorted_x = np.take_along_axis(x, order, axis=0)
    separated = sorted_x[1:] > sorted_x[:-1]
    weights = np.where(y > 0, 0.5 / (y > 0).sum(), 0.5 / (y < 0).sum())
    for _ in range(rounds):
        acc = np.cumsum((weights * y)[order], axis=0)[:-1]
        above_error = acc + weights[y < 0].sum()
        errors = np.where(separated, np.minimum(above_error, 1 - above_error), 1)
        j, d = np.unravel_index(errors.argmin(), errors.shape)
        err = np.clip(errors[j, d], 1.0e-5, 0.5)
        if err >= 0.499:
            break
        cut = float(sorted_x[j, d])
        sign = 1 if above_error[j, d] < 0.5 else -1
        value = float(0.5 * np.log((1 - err) / err) * sign)
        tests.append([names[d], cut, value])
        if err <= 1e-5:
            break
        weights *= np.exp(-value * y * np.where(x[:, d] > cut, 1.0, -1.0))
        weights /= weights.sum()
    return model


def score(features, model):
    """Signed margin. Empty programs never vote for a label."""
    result = np.zeros(len(next(iter(features.values()))))
    if not model["tests"]:
        return result - np.inf
    for name, cut, value in model["tests"]:
        result += np.where(features[name] > cut, value, -value)
    return result
