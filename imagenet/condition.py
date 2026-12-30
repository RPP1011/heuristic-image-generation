"""Class-specific conditional log density ratios estimated from training scores."""

import numpy as np
import torch as t
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
from features import log


def normalize(z):
    return z / z.std(1, keepdim=True).clamp_min(1e-12)


def groups(scores, y, columns, indices, classes, mask):
    # Pad inside small groups of classes only. Never count padding as observations.
    order = classes.argsort()
    rows = indices[order]
    counts = t.bincount(classes, minlength=len(columns))
    start = counts.cumsum(0) - counts
    means = []
    cov = []
    for k in range(0, len(columns), 10):
        sl = slice(k, k + 10)
        n = counts[sl]
        step = t.arange(int(n.max()), device=y.device)
        ix = rows[(start[sl, None] + step).clamp_max(len(rows) - 1)]
        cols = columns[sl]
        z = scores[ix[:, :, None], cols[:, None, :]]
        good = (step < n[:, None])[:, :, None]
        if mask:
            good = good & (y[ix][:, :, None] != cols[:, None, :])
        w = good.float()
        avg = (w * z).sum(1) / w.sum(1).clamp_min(1)
        delta = (z - avg[:, None]) * w
        means.append(avg)
        cov.append((delta.mT @ delta) / (w.mT @ w).clamp_min(1))
    return t.cat(means), t.cat(cov)


def eigen(x):
    a = x.contiguous().cpu().numpy()

    def part(i):
        return np.linalg.eigh(a[i])

    with threadpool_limits(limits=1), ThreadPoolExecutor(20) as pool:
        results = list(pool.map(part, range(len(a))))
    u, v = zip(*results)
    return t.as_tensor(np.stack(u), device=x.device), t.as_tensor(
        np.stack(v), device=x.device
    )


def ratio_model(u, v, P, Q, rank=32):
    # In centered coordinates, the density ratio has linear and quadratic terms.
    C = (P + Q) / 2
    scale = (C.diagonal(dim1=1, dim2=2).clamp_min(0.05) + 1).rsqrt()

    def standard(M):
        return M * scale[:, :, None] * scale[:, None, :]

    def precision(M):
        s, R = eigen(standard(M))
        s = s.clamp_min(1.0)
        return (R / s[:, None, :]) @ R.mT, s.log().sum(1)

    pos, ld = precision(P)
    neg, nd = precision(Q)
    A = (neg - pos) / 2
    diff = (u - v) * 0.5 * scale
    direction = ((pos + neg) @ diff[:, :, None]).squeeze(-1)
    offset = 0.5 * (nd - ld) + (diff * (A @ diff[:, :, None]).squeeze(2)).sum(1)
    cov = standard(C)
    metric = cov.clone()
    metric.diagonal(dim1=1, dim2=2).add_(0.15)
    L = t.linalg.cholesky(metric)
    values, vectors = eigen(L.mT @ A @ L)
    pick = values.abs().topk(rank).indices
    values = values.gather(1, pick)
    basis = t.linalg.solve_triangular(
        L.mT, vectors.gather(2, pick[:, None, :].expand(-1, L.size(1), -1)), upper=True
    )
    # Store each retained direction in symmetric 8-bit coordinates.
    peak = basis.abs().amax(1).clamp_min(1e-9) / 127
    code = (basis / peak[:, None, :]).round().clamp(-127, 127).to(t.int8)
    basis = code.float() * peak[:, None, :]
    discarded = A - (basis * values[:, None, :]) @ basis.mT
    offset += (discarded * cov).sum((1, 2))
    return dict(
        mid=((u + v) * 0.5).half(),
        scale=scale.half(),
        direction=direction.half(),
        offset=offset,
        quad=code,
        coef=values * peak.square(),
    )


def fit(a, y, std, power=1.35, width=512, rank=32):
    # a is a private training score buffer consumed by this operation.
    total = t.zeros(1000, 1000, device=y.device)
    neg = []
    for s, labels in zip(a.split(16384), y.split(16384)):
        s.div_(std**power)
        s.scatter_(1, labels[:, None], 0.0)
        s.div_(s.std(1, keepdim=True).clamp_min(1e-9))
        neg.append(s.scatter(1, labels[:, None], -t.inf).topk(4).indices)
        s.clamp_(-2.0, 4.0)
        total.index_add_(0, labels, s)
    bad = t.cat(neg)
    freq = t.bincount(bad[:, 0], minlength=1000).float()
    means = total / t.bincount(y, minlength=1000)[:, None].clamp_min(1)
    means.diagonal().fill_(-t.inf)
    cols = means.topk(width).indices
    ids = t.arange(len(y), device=y.device)
    u, P = groups(a, y, cols, ids, y, False)
    v, Q = groups(a, y, cols, ids.repeat_interleave(4), bad.flatten(), True)
    log("conditional moments", width)
    result = ratio_model(u, v, P, Q, rank)
    result.update(
        other=cols.short(),
        freq=(freq / freq.mean()).clamp_min(0.03).log(),
        std=std,
        power=power,
    )
    log("conditional rank", rank)
    return result


def terms(score, model, top=25):
    base = normalize(score / model["std"] ** model["power"])
    bonus = t.zeros_like(score)
    for z, b in zip(base.split(128), bonus.split(128)):
        ids = z.topk(top).indices
        sel = model["other"][ids].long()
        q = z.clamp(-2, 4).gather(1, sel.flatten(1)).reshape_as(sel)
        q = (q - model["mid"][ids]) * model["scale"][ids]
        plane = (q * model["direction"][ids]).sum(2) + model["offset"][ids]
        coords = t.matmul(q.unsqueeze(-2), model["quad"][ids].float()).squeeze(-2)
        val = plane + (coords.square() * model["coef"][ids]).sum(2)
        b.scatter_(1, ids, val.clamp(-10.0, 10.0))
    return base, bonus


def rank(raw, model):
    z, r = terms(raw, model, model["top"])
    return z - model["alpha"] * model["freq"] + model["eta"] * r
