"""Branch the prior, then compare completions at equal distance to training codes."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import generate_binary_structure, label
from scipy.spatial.distance import cdist

from .program import WEIGHTS, K, N, P, Vocabulary, pack
from .sample import equivalence

MODES = ("random", "closest", "seam", "attach")
RESULT = Path("run/assembly_contact.json")
TRIALS = 64
RETAIN = 8


def branch(index, rng):
    """First 16 slots in random order shared. Same kernel as assembly.sample."""
    chains = np.zeros((TRIALS, P), np.uint8)
    costs = np.zeros((TRIALS, len(index)), np.int16)
    order = rng.permutation(P)
    for t, slot in enumerate(order):
        m = 1 if t < P // 2 else TRIALS
        dist = costs[:m]
        weights = np.exp(-1.25 * (dist - dist.min(axis=1, keepdims=True)))
        offsets = index[:, slot] + K * np.arange(m)[:, None]
        votes = np.bincount(offsets.ravel(), weights.ravel(), minlength=m * K).reshape(
            m, K
        )
        totals = np.cumsum(votes, axis=1)
        sample = (totals <= rng.random((m, 1)) * totals[:, -1:]).sum(1)
        chains[:, slot] = sample
        costs += index[:, slot] != chains[:, slot, None]
    return chains, costs.min(1), order


def pool(index, rng):
    chains, d, order = branch(index, rng)
    eligible = chains[d == 5]
    _, ids = np.unique(eligible, axis=0, return_index=True)
    if len(ids) < RETAIN:
        return None
    return eligible[np.sort(ids)[:RETAIN]], order


def interfaces(groups):
    ids = np.arange(N**3).reshape(N, N, N)
    a, b = np.hstack(
        [
            np.stack((g[:-1].ravel(), g[1:].ravel()))
            for g in (np.moveaxis(ids, i, 0) for i in range(3))
        ]
    )
    cut = groups[a] != groups[b]
    return a[cut], b[cut]


def separation(field):
    """How much fourth-power mass is outside the strongest contiguous component?"""
    f = field.reshape((N,) * 3)
    mass = f.ravel().astype(float) ** 4
    if mass.sum() == 0:
        return [1.0] * 3
    penalties = []
    for threshold in (0.12, 0.22, 0.32):
        labels, _ = label(f >= threshold, structure=generate_binary_structure(3, 2))
        totals = np.bincount(labels.ravel(), weights=mass, minlength=2)[1:]
        penalties.append(
            float(1 - totals.max() / totals.sum()) if totals.sum() else 1.0
        )
    return penalties


class Selector:
    def __init__(self, model):
        self.model = model
        self.a, self.b = interfaces(model.groups)
        self.cost = np.stack([cdist(b, b, "sqeuclidean") for b in model.bank])
        self.equiv = equivalence(model)
        self.known = self.equiv[np.arange(P), model.index]

    def assess(self, q):
        f = self.model.decode(q)
        a, b = f[self.a].astype(float), f[self.b].astype(float)
        seam = np.sum((a - b) ** 2) / max(np.sum(a**2 + b**2), 1e-12)
        delta = self.cost[np.arange(P), q, self.model.index].sum(1)
        eq = self.equiv[np.arange(P), q]
        levels = separation(f)
        return {
            "hex": pack(q).hex(),
            "closest": float(delta.min()),
            "nearest_field_row": int(delta.argmin()),
            "seam": float(seam),
            "levels": levels,
            "attach": float(np.mean(levels)),
            "field_slots": int((self.known != eq).sum(1).min()),
        }

    def choose(self, options, order, attempt):
        candidates = [self.assess(q) for q in options]
        picks = {"random": 0}
        for mode in MODES[1:]:
            picks[mode] = int(np.argmin([r[mode] for r in candidates]))
        return {
            "attempt": attempt,
            "order": order.tolist(),
            "candidates": candidates,
            **{m: candidates[i]["hex"] for m, i in picks.items()},
        }


def produce(model, count, seed):
    sel = Selector(model)
    rng = np.random.default_rng(seed)
    rows = []
    for attempt in range(1, 50 * count + 1):
        got = pool(model.index, rng)
        if got is None:
            continue
        rows.append(sel.choose(*got, attempt))
        if len(rows) == count:
            return {"seed": seed, "attempts": attempt, "rows": rows}
    raise RuntimeError("Too few matched completions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    with np.load(WEIGHTS) as w:
        model = Vocabulary(w, "learned")
    result = produce(
        model, 128 if args.confirm else 12, 39045 if args.confirm else 39044
    )
    dest = RESULT if args.confirm else Path("cache/assembly/pilot_contact.json")
    dest.parent.mkdir(exist_ok=True, parents=True)
    dest.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    print(dest, result["attempts"])
