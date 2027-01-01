"""Compare role-specific evidence using out-of-fold agreement with RGB proposals."""

import numpy as np


def thresholds(records, minimum=3, shrink=10):
    """The highest supported tail agreement up to each score sets its rank.

    A held-out photograph contributes at most one (score, agreement) observation
    for this role. Tied scores enter the same tail. Unsupported tails abstain.
    """
    if minimum < 1 or shrink < 0:
        raise ValueError("Invalid minimum or shrinkage")
    if not len(records):
        return []
    scores, labels = np.asarray(records, float).T
    if not np.isfinite(scores).all() or not np.isin(labels, [0, 1]).all():
        raise ValueError("Expected a finite score and binary agreement")
    values, bins = np.unique(scores, return_inverse=True)
    totals = np.cumsum(np.bincount(bins)[::-1])[::-1]
    yes = np.cumsum(np.bincount(bins, weights=labels)[::-1])[::-1]
    steps = []
    best = 0
    for lower, count, good in zip(values, totals, yes):
        value = good / (count + shrink)
        if good >= minimum and value > best:
            steps.append([float(lower), float(value), int(good), int(count)])
            best = value
    return steps


def agreement(value, steps):
    rank = 0.0
    for lower, estimate, _, _ in steps:
        if value < lower:
            break
        rank = estimate
    return rank
