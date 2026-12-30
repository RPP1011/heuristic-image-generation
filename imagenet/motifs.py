"""A matched experiment with ordered and unordered 3x3 visual neighborhoods."""

from pathlib import Path
from functools import lru_cache
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import time, sys
import numpy as np
import torch as t
from features import log, parameters
from source import order, split, shards
from layout import signed, pack, transform, spatial
from region import extract
from observe import prefetch, files
from photos import read, rectangle, decode

K = 384
C = 96
D = K * (2 * C + 1)
TYPES = ("bag", "motif")
root = Path("motifbank")


def load(name):
    return t.load(name + ".pt", map_location="cuda", weights_only=True)


def descriptor(x, d, axes):
    grid, resid, mu, fine = extract(x, d)
    appearance = signed(
        (resid[:, :, :32] - resid[:, :, 32:33] * mu) / d["prior"].sqrt()[None, :, None]
    )
    coarse = (transform(grid) - axes["mu"]) @ axes["axes"]
    pair = t.cat([pack(appearance)] + [pack(signed(a)) for a in spatial(coarse)[1:]], 1)
    local = (transform(fine) - axes["mu"]) @ axes["axes"][:, -C:].flip(1)
    return pair, local.half()


@lru_cache(None)
def indices():
    img = t.arange(144, device="cuda").reshape(12, 12)
    allix = []
    sizes = []
    for r in (1, 2, 3):
        side = 12 - 2 * r
        allix.append(
            t.stack(
                [
                    img[a * r : a * r + side, b * r : b * r + side].flatten()
                    for a in range(3)
                    for b in range(3)
                ],
                1,
            )
        )
        sizes.extend([r] * (side * side))
    return t.cat(allix), t.tensor(sizes, device="cuda")


def stats(x, n):
    # Empirical mean and partially whitened principal axes.
    x = x.float()
    m = x.mean(0)
    u = (x - m).half()
    cov = t.mm(u.T, u, out_dtype=t.float32) / len(u)
    s, v = t.linalg.eigh(cov.double())
    axes = v[:, -n:].flip(1).float()
    s = s[-n:].flip(0).float().clamp_min(1e-9)
    return m, axes / s**0.45 * s.median() ** (-0.05)


def representations(cells, model, shuffle=False):
    ix, rad = indices()
    win = cells[:, ix, :]
    pooled = win.float().mean(2)
    avg = ((pooled - model["avg_mu"]) @ model["avg_axes"]).clamp(-4, 4)
    # Keep the same nine cell values for the location-free control.
    if shuffle:
        # Change all eight outer positions, leave the center and window support fixed.
        win = win[:, :, [5, 6, 3, 8, 4, 0, 7, 2, 1]]
    r = win[:, :, :, :64].float() - pooled[:, :, None, :64]

    def project(q):
        z = (q.flatten(2) - model["diff_mu"]).half() @ model["diff_axes"].half()
        return t.cat([avg[:, :, :48], z.float()], -1).clamp_(-4, 4)

    return avg, t.cat([project(r), project(r[:, :, [2, 1, 0, 5, 4, 3, 8, 7, 6]])], 1)


def train_mix(x):
    x = x.float()
    mean = x[t.randperm(len(x), device="cuda")[:K]].clone()
    for step in range(10):
        num = den = 0
        for a in x.split(65536):
            idx = (a.half() @ mean.T.half() - 0.5 * mean.square().sum(1)).argmax(1)
            w = t.zeros(len(a), K, device="cuda", dtype=t.half)
            w.scatter_(1, idx[:, None], 1)
            num = num + t.mm(w.T, a.half(), out_dtype=t.float32)
            den = den + w.sum(0, dtype=t.float32)
        mean = t.where((den > 20)[:, None], num / den[:, None].clamp_min(1), mean)
    var = t.full_like(mean, 0.8)
    prior = t.ones(K, device="cuda") / K
    for step in range(14):
        mat, bias = parameters(mean, var, prior)
        den = num = 0
        for a in x.split(65536):
            z = t.cat([a, a.square()], 1).half()
            w = (t.mm(z, mat, out_dtype=t.float32) + bias).softmax(1)
            den = den + w.sum(0)
            num = num + t.mm(w.T.half(), z, out_dtype=t.float32)
        m, v = (num / den[:, None].clamp_min(0.01)).chunk(2, 1)
        mean = m.clone()
        var = (v - mean.square()).clamp_min(0.18)
        prior = den.clamp_min(1) / den.clamp_min(1).sum()
    log("active patterns", int((den > 20).sum()), "min mass", float(den.min()))
    mat, bias = parameters(mean, var, prior)
    return dict(mat=mat, bias=bias, mu=mean, var=var, prior=prior)


def posterior(z, m):
    temp = 1.45
    logits = t.mm(z, m["mat"], out_dtype=t.float32)
    return ((logits + m["bias"]) / temp).softmax(1)


def fisher(x, m, explain=False):
    n, p, d = x.shape
    assert d == C
    z = t.cat([x, x.square()], -1).half()
    w = posterior(z.flatten(0, 1), m).reshape(n, p, K)
    # Weight the larger neighborhoods slightly more to partially offset their smaller counts.
    rad = indices()[1].repeat(p // 200)
    w = w * (1 + 0.35 * (rad - 1))[None, :, None]
    mass = w.sum(1)
    stat = t.bmm(w.mT.half(), z, out_dtype=t.float32)
    u, v = stat.chunk(2, 2)
    mu, var, prior = m["mu"], m["var"], m["prior"]
    a = mass.unsqueeze(-1)
    v = t.cat(
        [
            a - a.sum(1, keepdim=True) * prior[:, None],
            (u - a * mu) * var.rsqrt(),
            (v - 2 * mu * u + a * (mu.square() - var)) * (0.70710678 / var),
        ],
        2,
    )
    v = signed(v / prior.sqrt()[:, None])
    v = v / v.norm(dim=2, keepdim=True).clamp_min(0.0001).sqrt()
    if explain:
        return pack(v), w
    return pack(v)


def getset(i):
    chosen = set(split(i)[0][:96])
    return [rectangle(decode(buf), 288) for j, buf, _ in read(i, chosen)]


def learn(d, axes):
    t.manual_seed(222)
    groups = defaultdict(list)
    rows = []

    def add(items):
        x = t.as_tensor(np.stack(items), device="cuda")
        rows.append(descriptor(x, d, axes)[1])

    with ThreadPoolExecutor(6) as pool:
        for a in pool.map(getset, order[:64]):
            for x in a:
                groups[x.shape].append(x)
                if len(groups[x.shape]) >= 32:
                    add(groups.pop(x.shape))
    for items in groups.values():
        add(items)
    data = t.cat(rows)
    assert len(data) == 6144
    log("regional sample", data.shape)
    ix = indices()[0]
    mean = []
    diff = []
    for b in data.split(32):
        win = b[:, ix, :].float()
        m = win.mean(2)
        mean.append(m.flatten(0, 1))
        # A balanced sample of the three spacings trains the contrast transform.
        q = t.cat([t.arange(i, i + 40, device="cuda") for i in (0, 100, 160)])
        x = win[:, q, :, :64] - m[:, q, None, :64]
        x[::2] = x[::2].index_select(
            2, t.tensor([2, 1, 0, 5, 4, 3, 8, 7, 6], device="cuda")
        )
        diff.append(x.flatten(2).flatten(0, 1).half())
    model = {}
    model["avg_mu"], model["avg_axes"] = stats(t.cat(mean), 96)
    model["diff_mu"], model["diff_axes"] = stats(t.cat(diff), 48)
    del mean, diff
    training = [[], []]
    for cells in data.split(32):
        bag, ordered = representations(cells, model)
        training[0].append(bag.flatten(0, 1).half())
        # Each neighborhood contributes once, half at each mirror orientation.
        a = ordered.view(len(cells), 2, 200, C)
        z = t.arange(len(cells), device="cuda")
        training[1].append(a[z, z % 2].flatten(0, 1).half())
    for k, tr in zip(TYPES, training):
        log("dictionary", k, len(data) * 200)
        model[k] = train_mix(t.cat(tr))
    t.save(model, "motifs.pt")
    return model


def check(model):
    t.manual_seed(721)
    a = t.randn(5, 144, 96, device="cuda").half() * 0.08
    u, v = representations(a, model)
    u1, v1 = representations(a, model, True)
    assert t.equal(u, u1)
    assert t.equal(fisher(u, model["bag"]), fisher(u1, model["bag"]))
    f, g = fisher(v, model["motif"]), fisher(v1, model["motif"])
    changed = float((f != g).float().mean())
    assert changed > 0.01 and f.shape == (5, D)
    mirror = a.reshape(5, 12, 12, C).flip(2).reshape_as(a)
    b = fisher(representations(mirror, model)[1], model["motif"])
    sim = float(
        ((f.float() * b).sum(1) / (f.float().norm(dim=1) * b.float().norm(dim=1))).min()
    )
    log("permutation", changed, "mirror similarity", sim)
    assert sim > 0.995


def observe(d, axes, m, ids):
    root.mkdir(exist_ok=True)
    start = time.time()
    n = 0
    for j, i in enumerate(ids):
        if (root / f"{i}.ok").exists():
            continue
        sizes = [80896, D, D]
        feat = [
            t.empty((shards[i][1], dim), device="cuda", dtype=t.int8) for dim in sizes
        ]
        cache = t.empty(len(feat[0]), 144, C, device="cuda", dtype=t.half)
        labels = np.full(len(cache), -1, np.int16)
        for idx, arr, y in prefetch(files(i, 288, 22)):
            x = t.as_tensor(arr, device="cuda")
            for a in range(0, len(x), 32):
                sl = idx[a : a + 32]
                baseline, cells = descriptor(x[a : a + 32], d, axes)
                bag, shape = representations(cells, m)
                feat[0][sl] = baseline
                feat[1][sl] = fisher(bag, m["bag"])
                feat[2][sl] = fisher(shape, m["motif"])
                cache[sl] = cells
            labels[idx] = y
        assert labels.min() >= 0
        for k, buf in zip(("pair", *TYPES), feat):
            assert buf.float().norm(dim=1).min() > 100
            np.save(root / f"{i}{k}.npy", buf.cpu().numpy())
            if i < 310:
                aa = split(i)[0]
                np.save(
                    root / f"{i}{k}_sum.npy",
                    buf[aa].sum(0, dtype=t.int32).cpu().numpy(),
                )
        if i < 310:
            np.save(root / f"{i}cells.npy", cache[split(i)[2]].cpu().numpy())
        np.save(root / f"{i}y.npy", labels)
        (root / f"{i}.ok").write_text("done")
        n += len(cache)
        log("encoded", i, j + 1, n, round(n / (time.time() - start), 1))


if __name__ == "__main__":
    d, axes = load("code"), load("layout_axes")
    m = learn(d, axes) if "fit" in sys.argv else load("motifs")
    if "check" in sys.argv:
        check(m)
    if "train" in sys.argv:
        observe(d, axes, m, order)
    if "val" in sys.argv:
        observe(d, axes, m, range(310, 324))
