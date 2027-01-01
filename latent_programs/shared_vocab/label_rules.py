"""Induce one interpretable detector per role from reusable measured primitives.

Each detector is an OR of short AND clauses. Training expects a binary target
for each label, so a window can provide evidence for more than one label.
At prediction time only the measurements and learned comparisons are read.
"""

import numpy as np

from .region_primitives import proposals


def discover(features, positive, groups, *, minimum=3, depth=5, clauses=3):
    """Cover positives with rules that remove distractors in the same feature space.

    Require support across photographs. A missing rule is an abstention.
    """
    y = np.asarray(positive, bool)
    groups = np.asarray(groups)
    names = list(features)
    x = np.array(list(features.values()), dtype=np.float32)
    if x.shape != (len(names), len(y)) or groups.shape != y.shape:
        raise ValueError("Expected one measurement and group per candidate")
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite measurements")
    support = len(np.unique(groups[y]))
    model = {"positive_photos": support, "clauses": []}
    if support < minimum or not (~y).any():
        return model
    available = np.ones(len(y), bool)
    for _ in range(clauses):
        keep = available.copy()
        pos = keep & y
        if len(np.unique(groups[pos])) < minimum:
            break
        tests = []
        for _ in range(depth):
            pos, neg = keep & y, keep & ~y
            if not neg.any():
                break
            # Thresholds are observed positive quantiles. Include strict tails.
            p = x[:, pos]
            cuts = np.quantile(p, np.linspace(0, 1, 11), axis=1, method="nearest").T
            best = None
            base = (pos.sum() + 1) / (keep.sum() + 2)
            for d, thresholds in enumerate(cuts):
                a = np.sort(p[d])
                b = np.sort(x[d, neg])
                for op in ("<=", ">="):
                    if op == "<=":
                        tp = np.searchsorted(a, thresholds, side="right")
                        fp = np.searchsorted(b, thresholds, side="right")
                    else:
                        tp = len(a) - np.searchsorted(a, thresholds)
                        fp = len(b) - np.searchsorted(b, thresholds)
                    # Information gain with a prior against tiny clauses.
                    gain = tp * np.log((tp + 1) / ((tp + fp + 2) * base))
                    for j in np.argsort(-gain):
                        if gain[j] <= 0 or (best and gain[j] <= best[0]):
                            break
                        if tp[j] < minimum or fp[j] >= len(b):
                            continue
                        cut = thresholds[j]
                        mask = x[d] <= cut if op == "<=" else x[d] >= cut
                        if len(np.unique(groups[mask & pos])) >= minimum:
                            best = (float(gain[j]), names[d], op, float(cut), mask)
                            break
            if best is None:
                break
            _, name, op, cut, mask = best
            tests.append([name, op, cut])
            keep &= mask
        if not tests:
            break
        hits = int((keep & y).sum())
        errors = int((keep & ~y).sum())
        model["clauses"].append(
            {
                "all": tests,
                "photos": len(np.unique(groups[keep & y])),
                "positive": hits,
                "negative": errors,
                "weight": (hits + 1) / (hits + errors + 2),
            }
        )
        available[keep & y] = False
    return model


def score(features, model):
    """Return the highest matching clause weight, zero for unsupported candidates."""
    values = np.zeros(len(next(iter(features.values()))), dtype=np.float32)
    for clause in model["clauses"]:
        inside = np.ones(len(values), bool)
        for name, op, cut in clause["all"]:
            x = features[name]
            if op == "<=":
                inside &= x <= cut
            elif op == ">=":
                inside &= x >= cut
            else:
                raise ValueError(op)
        values[inside] = np.maximum(values[inside], clause["weight"])
    return values


def detect(gray, models, *, minimum=0.5):
    """Run all role programs independently over the same proposal bank."""
    rects, f = proposals(gray)
    found = []
    for role, model in models.items():
        weights = score(f, model)
        for j in np.flatnonzero((weights > 0) & (weights >= minimum)):
            found.append((role, rects[j].tolist(), float(weights[j])))
    return sorted(found, key=lambda row: -row[2])
