"""Projected least squares on full patches, hidden quadrants and fine detail."""

import numpy as np
import torch

from fit_vocabulary import norm, project, tensor
from predict import ARMS, SEEDS, visible
from vocabulary import RUN, books, expand


def patches(x, s):
    n = 128 // s
    return x.view(-1, n, s, n, s).permute(0, 1, 3, 2, 4).reshape(-1, s * s)


def reduce(a, s, d):
    return a.view(-1, s // d, d, s // d, d).mean((2, 4)).flatten(1)


def repeat(a, s, d):
    return (
        a.view(-1, s // d, s // d)
        .repeat_interleave(d, 1)
        .repeat_interleave(d, 2)
        .flatten(1)
    )


def match(obs, library):
    a = library - library.mean(1, keepdim=True)
    std = a.norm(dim=1).clamp_min(1e-4)
    score, k = ((obs - obs.mean(1, keepdim=True)) @ (a / std[:, None]).T).max(1)
    gain = score.clamp_min(0) / std[k]
    bias = obs.mean(1) - gain * library.mean(1)[k]
    return k, gain, bias


def step(x, b, s, arm):
    # Fixed routing in this update. Re-select IDs, offsets and gains next round.
    ids, gain, bias = match(x, b)
    correction = torch.zeros_like(b)
    precision = torch.zeros_like(b)

    def add(k, g, err, w, mask=None):
        delta = torch.zeros_like(b).index_add_(0, k, g[:, None] * err)
        mass = torch.zeros(len(b), device=b.device).index_add_(0, k, g.square())
        support = 1 if mask is None else mask[None, :]
        correction.add_(delta * w * support)
        precision.add_(mass[:, None] * w * support)

    add(ids, gain, x - (bias[:, None] + gain[:, None] * b[ids]), 1)
    if arm in ("mask", "joint"):
        # Four disjoint targets. Total target area equals one full patch.
        for corner in range(4):
            seen = torch.as_tensor(visible(s, corner), device=x.device)
            k, g, c = match(x[:, seen], b[:, seen])
            add(k, g, x - (c[:, None] + g[:, None] * b[k]), 1, ~seen)
    if arm in ("scale", "joint"):
        obs = reduce(x, s, 2)
        small = reduce(b, s, 2)
        k, g, _ = match(obs, small)
        detail = b - repeat(small, s, 2)
        residual = x - repeat(obs, s, 2) - g[:, None] * detail[k]
        add(k, g, residual, 1)
    return norm(b + 0.7 * correction / precision.clamp_min(1))


def fit(train, seed):
    warm = books()
    rng = np.random.default_rng(seed)
    archive = {}
    children = {arm: warm[0] for arm in ARMS}
    for j in range(1, 4):
        s = 4 << j
        raw = patches(train, s)
        eligible = torch.where(raw.std(1) > 4)[0].cpu().numpy()
        idx = rng.choice(eligible, 32768, replace=False)
        x = raw[idx].contiguous()
        for arm in ARMS:
            b = tensor(warm[j])
            for _ in range(8):
                updated = step(x, b, s, arm)
                rule = project(updated.cpu().numpy(), children[arm])
                parent = expand(children[arm], rule)
                b = tensor(parent)
            archive[f"{arm}_{j}"] = rule
            children[arm] = parent
            assert torch.isfinite(b).all()
            print(seed, s, arm, flush=True)
    np.savez_compressed(RUN / f"predict_{seed}.npz", **archive)


if __name__ == "__main__":
    x = tensor(np.load("cache/evolve.npz")["x"]).mean(-1)
    print(torch.cuda.get_device_name(), len(x))
    for seed in SEEDS:
        fit(x, seed)
