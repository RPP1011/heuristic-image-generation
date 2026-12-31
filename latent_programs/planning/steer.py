"""Bounded steering of a frozen planner. Use only caption and split weights."""

import numpy as np
from scipy.special import softmax

from planning import intent


def field(weights, text, *, spatial=False):
    """Subtract the token-frequency-weighted log evidence of a generic word."""
    plans = intent.plan(weights, [text])
    if not intent._coefficients(weights, [text]).nnz:
        return {n: np.zeros((n, n, 128)) for n in (8, 16)}
    prior = weights["support"].astype(float)
    prior /= prior.sum()
    output = {}
    for n in (8, 16):
        signed = []
        for var, key in zip(plans[n], ("split", "place"), strict=True):
            archive = weights[f"{key}{n}"]
            mean = np.tensordot(prior, archive, axes=(0, 0)) / 64
            signed.append(np.repeat(var - mean, n * n, axis=0))
        y, x = np.indices((n, n)).reshape(2, -1)
        evidence = intent.vote(weights, n, {n: signed}, y, x)
        output[n] = evidence.reshape(n, n, 128)
        if spatial:
            # Project out all components preserved on average by tile shuffling.
            size = n // 8
            cells = output[n].reshape(8, size, 8, size, 128)
            cells -= cells.mean((0, 2), keepdims=True)
    return output


def tilt(p, direction, budget=0.12):
    """Maximize expected evidence subject to a local forward KL limit and gain cap."""
    if budget < 0 or not np.isfinite(budget):
        raise ValueError("invalid divergence budget")
    logp = np.log(p)
    lo = np.zeros((len(p), 1))
    hi = np.full_like(lo, 6.0)
    if budget > 0:
        for _ in range(12):
            gain = 0.5 * (lo + hi)
            q = softmax(logp + gain * direction, axis=1)
            feasible = np.sum(q * (np.log(q) - logp), axis=1, keepdims=True) <= budget
            lo = np.where(feasible, gain, lo)
            hi = np.where(feasible, hi, gain)
    q = softmax(logp + lo * direction, axis=1) if budget > 0 else p
    kl = np.sum(q * (np.log(q) - logp), axis=1)
    return q, lo[:, 0], kl


class Steering:
    """Sample at unchanged uniform draws. Each draw is replayable with a split ID."""

    def __init__(self, weights, text, seed, budget=0.12, *, spatial=False):
        self.rng = np.random.default_rng(seed)
        self.rng.random()  # Layout consumes a variate even if explicitly fixed.
        self.direction = field(weights, text, spatial=spatial)
        self.budget = budget
        self.traces = []

    def __call__(self, n, y, x, p):
        d = self.direction[n][y, x]
        q, gain, kl = tilt(p, d, self.budget)
        u = self.rng.random(len(y))
        chosen = (u[:, None] > q.cumsum(1)).sum(1).clip(max=127)
        for k, j in enumerate(chosen):
            self.traces.append(
                {
                    "scale": n,
                    "y": int(y[k]),
                    "x": int(x[k]),
                    "id": int(j),
                    "gain": float(gain[k]),
                    "kl": float(kl[k]),
                    "evidence": float(d[k, j]),
                    "draw": float(u[k]),
                    "p": float(p[k, j]),
                    "q": float(q[k, j]),
                }
            )
        return chosen


def generate(model, text, seed=0, layout=None, budget=0.12, *, spatial=False):
    rule = Steering(model.w["intent"], text, seed, budget, spatial=spatial)
    grid, program, _ = model.generate(text, seed, layout=layout, couple_to=rule)
    program["steering"] = {"budget": budget, "spatial": spatial, "changes": rule.traces}
    return grid, program
