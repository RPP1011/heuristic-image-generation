"""Select small combinations of primitives using support from other photographs."""

from itertools import combinations

import numpy as np


def discretize(features, cuts):
    """Each shared measurement has seven boundaries. Ties use the lower bin."""
    fields = {}
    for name, edges in cuts.items():
        edge = np.asarray(edges, float)
        x = np.asarray(features[name])
        if (
            edge.shape != (7,)
            or x.ndim != 1
            or not np.isfinite(edge).all()
            or np.any(np.diff(edge) < 0)
            or not np.isfinite(x).all()
        ):
            raise ValueError("Expected finite measurements and seven sorted boundaries")
        fields[name] = np.searchsorted(edge, x, side="left").astype("u1")
    return fields


def _codes(fields, terms):
    if len(terms) == 1:
        return fields[terms[0]]
    a, b = terms
    return fields[a] * 8 + fields[b]


def background(fields, degree=2):
    """Count ordinary regions once for all labels. No category input."""
    if degree not in (1, 2):
        raise ValueError("Expected single features or feature pairs")
    for terms in combinations(fields, degree):
        bins = 8**degree
        counts = np.bincount(_codes(fields, terms), minlength=bins)
        yield terms, (counts + 1) / (counts.sum() + bins)


def discover(fields, baseline, groups, indices, *, minimum=3, limit=6, prior=12):
    """Evaluate predictive lift with all positives from the same photo excluded.

    The comparison population is common to all roles. Smoothing shrinks sparse
    cells toward this population. A primitive may enter only one selected table.
    """
    idx = np.unique(np.asarray(indices, dtype=int))
    groups = np.asarray(groups)
    if prior <= 0 or minimum < 2 or limit < 1:
        raise ValueError("Invalid support, prior or table count")
    if len(idx) and (idx[0] < 0 or idx[-1] >= len(groups)):
        raise ValueError("Positive index outside proposal set")
    photos, group, n = np.unique(groups[idx], return_inverse=True, return_counts=True)
    if len(photos) < minimum:
        return []
    sample = {k: x[idx] for k, x in fields.items()}
    total = len(idx) - n[group]
    # Every photo has equal influence when comparing sets of measurements.
    weights = 1 / (len(photos) * n[group])
    ranked = []
    for names, freq in baseline.items():
        labels = _codes(sample, names)
        bins = len(freq)
        count = np.bincount(labels, minlength=bins)
        key = group * bins + labels
        elsewhere = count[labels] - np.bincount(key)[key]
        lift = (elsewhere / freq[labels] + prior) / (total + prior)
        utility = float(weights @ np.log(lift))
        if utility > 0:
            ranked.append((utility, names, count))
    chosen, used = [], set()
    for utility, names, count in sorted(ranked, key=lambda row: -row[0]):
        if used.intersection(names):
            continue
        values = np.log((count / baseline[names] + prior) / (len(idx) + prior))
        chosen.append(
            {
                "fields": list(names),
                "gain": round(utility, 6),
                "log_lift": values.round(6).tolist(),
            }
        )
        used.update(names)
        if len(chosen) == limit:
            break
    return chosen


def score(fields, model):
    """Add evidence in log units. The ranking score is not a probability."""
    terms = model["tables"]
    out = np.zeros(len(next(iter(fields.values()))))
    if not terms:
        return out - np.inf
    for term in terms:
        out += np.asarray(term["log_lift"])[_codes(fields, term["fields"])]
    return out
