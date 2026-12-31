"""Exact marginalization over pose variables for a shared scene environment."""

import hashlib
from collections import defaultdict
from functools import lru_cache

import numpy as np

from claims.data import ROOT as OLD

from .data import ROOT


@lru_cache(2)
def vocabulary(lessons=True):
    out = defaultdict(list)
    for phase in ["base", "lessons"] if lessons else ["base"]:
        with (
            np.load(ROOT / (phase + ".npz")) as m,
            np.load(OLD / (phase + ".npz")) as p,
        ):
            assert np.array_equal(m["words"], p["words"])
            assert not set(out).intersection(p["words"])
            for w, params, ids, stats in zip(
                p["words"], p["params"], p["bindings"], m["statistics"], strict=True
            ):
                out[str(w)].append((params, ids, stats))
    return dict(out)


def prior(n):
    x = 0.81 ** np.arange(n)
    return x / x.sum()


def descriptor(s):
    # 4 x 4 regional means, RGB5 units. Forecasting uses only the outer
    # half of this band, generation uses all 12 border blocks.
    n = len(s) // 4
    a = s.astype(float).reshape(4, n, 4, n, 3).mean((1, 3))
    return a[np.maximum(*np.abs(np.indices((4, 4)) - 1.5)) > 1]


def likelihood(a, b):
    d = a[:, None] - b[None]
    # Penalize differences in the mean and relative spatial profile separately.
    center = d.mean(2, keepdims=True)
    dist = (center**2).mean((2, 3)) / 3.0**2 + ((d - center) ** 2).mean((2, 3)) / 4.0**2
    return np.exp(-0.5 * dist)


def rng(seed, w, j):
    digest = hashlib.sha256(f"{seed}/{w}/{j}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


def posterior(modes, independent=False):
    values = [np.stack([descriptor(m[2] * (31 / 255)) for m in rows]) for rows in modes]
    environments = np.concatenate(values)
    base = np.concatenate([prior(len(v)) for v in values]) / len(values)
    logp = np.log(base)
    conditionals = []
    for v in values:
        p = prior(len(v)) * likelihood(environments, v)
        if independent:
            p[:] = prior(len(v))
        total = p.sum(1)
        logp += np.log(total)
        conditionals.append(p / total[:, None])
    prob = np.exp(logp - logp.max())
    return prob / prob.sum(), conditionals


def infer(terms, seed, vocab, *, independent=False):
    if seed < 0:
        raise ValueError("Choose a nonnegative seed.")
    keys = [(w, terms[:i].count(w)) for i, w in enumerate(terms)]
    order = sorted(keys)
    modes = [vocab[w] for w, _ in order]
    prob, conditional = posterior(modes, independent)
    pivot = int(rng(seed, "setting", 0).choice(len(prob), p=prob))
    anchors = [(w, k) for w, _ in order for k in range(len(vocab[w]))]
    choice = {}
    for key, project in zip(order, conditional, strict=True):
        sampler = rng(seed, *key)
        k = int(sampler.choice(project.shape[1], p=project[pivot]))
        choice[key] = (k, sampler, project[pivot].tolist())
    return [choice[t] for t in keys], anchors[pivot], prob.tolist()
