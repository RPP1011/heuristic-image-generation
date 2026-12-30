"""Ridge, within-class response variation, and the hardest competing classes."""

import torch as t
from features import log
from systemfit import readall, D, SIZE, split, centered


def train_blocks(mean, full):
    for i, raw, y in readall():
        if not full:
            ids = split(i)[0]
            raw, y = raw[ids], y[ids]
        for b, r in zip(raw.split(2048), y.split(2048)):
            yield centered(b, mean), r


def matmul(x, w):
    return t.mm(x, w, out_dtype=t.float32)


def adjust(w, g):
    rho = 0.65
    a = t.eye(1000, device=w.device) - rho * (g.sums.T @ w) / g.count[:, None]
    return t.linalg.solve(a.T, w.T).T.contiguous()


def score_train(mean, full, w):
    yout = []
    scores = []
    w = w[:D].half().contiguous()
    for x, y in train_blocks(mean, full):
        scores.append(matmul(x, w))
        yout.append(y)
    return t.cat(scores), t.cat(yout)


def dispersion(a, y):
    # Zero true labels before estimating how strongly each class responds to negatives.
    z = 0.0
    q = 0.0
    for b, r in zip(a.split(32768), y.split(32768)):
        u = b.scatter(1, r[:, None], 0.0)
        z = z + u.sum(0)
        q = q + u.square().sum(0)
    return (q / len(a) - (z / len(a)).square()).clamp_min(1e-15).sqrt()


def patterns(a, y):
    n = t.bincount(y, minlength=1000)

    def sums(q):
        return t.zeros(1000, device=y.device).index_add_(0, y, q)

    def orth(q, basis):
        q = q - (sums(q) / n)[y]
        for r in basis:
            q = q - sums(q * r)[y] * r
        return q * sums(q * q).clamp_min(1e-20).rsqrt()[y]

    pos = orth(a.gather(1, y[:, None]).flatten(), [])
    sec = orth(pos.square(), [pos])
    third = orth(pos**3, [pos, sec])
    std = dispersion(a, y)
    neg = []
    for s, l in zip(a.split(16384), y.split(16384)):
        u = s / std.pow(1.25)
        u.scatter_(1, l[:, None], -t.inf)
        neg.append(u.topk(8).indices)
    return t.stack([pos, sec, third], 1), t.cat(neg)


def counts_for_neg(y, j):
    cnt = t.bincount(j.flatten(), minlength=1000).clamp_min(1).float()
    ci = t.bincount((y[:, None] * 1000 + j).flatten(), minlength=1000000).view(
        1000, 1000
    )
    norm = cnt.rsqrt()
    return norm, ci * norm / t.bincount(y, minlength=1000)[:, None]


def constraints(mean, full, g, y, pos, idx):
    # One matrix of 5,000 right hand sides, including three positive
    # directions per class and the two groups of competitors.
    q = t.zeros(SIZE, 5000, device="cuda")
    rivals = [idx[:, :2], idx[:, 2:]]
    stats = [counts_for_neg(y, r) for r in rivals]
    shift = 0
    h0 = None
    for x, l in train_blocks(mean, full):
        if h0 is None:
            h0 = x[:1024].float()
        rg = slice(shift, shift + len(x))
        weight = t.zeros((len(x), 5, 1000), device="cuda")
        weight[:, :3].scatter_(2, l[:, None, None].expand(-1, 3, 1), pos[rg, :, None])
        for b, r in enumerate(rivals):
            j = r[rg]
            weight[:, 3 + b].scatter_(1, j, stats[b][0][j])
        weight = (weight.flatten(1) * 32).half()
        for k in range(0, 5000, 1000):
            q[:D, k : k + 1000].add_(matmul(x.T, weight[:, k : k + 1000]), alpha=1 / 32)
        shift += len(l)
    assert shift == len(y)
    for b, (_, m) in enumerate(stats):
        q[:, 3000 + b * 1000 : 4000 + b * 1000].addmm_(g.sums, m, alpha=-1)
    rhs = t.zeros((SIZE, 1024), device="cuda")
    rhs[:D] = h0.T
    log("constraint summaries", shift)
    sol = g.solve(t.cat([q, rhs], 1))
    leverage = (sol[:D, 5000:] * h0.T).sum(0).mean()
    assert 0 < leverage < 1
    log("leverage", float(leverage))
    return q, sol[:, :5000], stats, leverage


def woodbury(w, q, v, reg):
    # Per-class 5 x 5 systems for a low-rank update of the ridge penalty.
    h = t.zeros((1000, 5, 5), device=w.device)
    b = t.zeros((1000, 5), device=w.device)
    for sl in range(0, len(w), 16384):
        r = slice(sl, sl + 16384)
        a = q[r].view(-1, 5, 1000)
        b += (a * w[r, None, :]).sum(0).T
        for k, f in enumerate(v[r].view(-1, 5, 1000).unbind(1)):
            h[:, :, k] += (a * f[:, None, :]).sum(0).T
    h = 0.5 * (h + h.mT)
    h.diagonal(dim1=1, dim2=2).add_(
        t.tensor(reg, device=w.device).float().clamp_min(1e-9).reciprocal()
    )
    coeff = t.linalg.solve(h, b[:, :, None]).squeeze(-1)
    out = w.clone()
    for j, vv in enumerate(v.split(1000, 1)):
        out.addcmul_(vv, coeff[:, j], value=-1)
    return out, coeff


def corrected(a, y, idx, stats, coeff, h):
    # Approximate the influence of mining a false positive from the same training row.
    negcoeff = coeff[:, 3:] * (h / (1 - h))
    for j, (norm, m) in enumerate(stats):
        r = idx[:, :2] if j == 0 else idx[:, 2:]
        a.scatter_add_(1, r, (norm * negcoeff[:, j])[r])
        for s, g in zip(a.split(32768), y.split(32768)):
            s -= m[g] * negcoeff[:, j]
    return a


def pack(w):
    # Independent scale per class and Gaussian, further corrected for the
    # within-word coordinate variance. Four bits per coefficient.
    a = w[:D].reshape(-1, 241, 1000)
    scale = a.square().mean(1).clamp_min_(1e-22).sqrt_()
    f = (a / scale[:, None, :]).square().mean(2).sqrt().clamp(0.1, 10).pow(0.75)
    step = f[:, :, None] * scale[:, None, :] * (0.39)
    signed = (a / step).round().clamp_(-7, 7).to(t.int8)
    q = (signed.view(-1, 1000) + 7).byte()
    return dict(bits=q[::2] | (q[1::2] << 4), scale=scale, f=f)


def unpack(p):
    q = p["bits"]
    a = t.stack([q & 15, q >> 4], 1).view(-1, 241, 1000).float() - 7
    return (a * p["f"][:, :, None] * p["scale"][:, None, :] * 0.39).view(D, 1000)
