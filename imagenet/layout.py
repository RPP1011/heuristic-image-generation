"""Second-order spatial features from the frozen ImageNet visual vocabulary."""

from functools import lru_cache
import torch as t
import numpy as np
from features import sample, flip_idx, project, colors, _weight, log
from pathlib import Path
from observe import prefetch, files
from source import order, split, shards
import sys, time

SCALES = (288, 204, 144, 102, 72, 51, 36)
STEPS = (3, 2, 2, 1, 1, 1, 1)
G = 8
C = 128
K = 992
A = K * 32
P = C * C
names = ["appearance", "unordered", "local", "vertical", "horizontal"]
widths = [A, P, P, P, P]
out = Path("spbank")


@lru_cache(None)
def weights(h, w):
    centers = (t.arange(G, device="cuda") + 0.5) / G
    pieces = []
    for level, step in zip(SCALES, STEPS):
        n, m = [int(v * level / min(h, w) + 1e-5) // 3 for v in [h, w]]

        def support(size):
            x = (t.arange(0, size - 3, step, device="cuda") + 2) / size
            return (1 - G * (x[:, None] - centers).abs()).clamp_min(0)

        left, right = support(n), support(m)
        a = (left[:, None, :, None] * right[None, :, None, :]).reshape(-1, G * G)
        # Each scale gets comparable mass. Small grids contribute to several cells.
        pieces.append(a / len(a))
    a = t.cat(pieces)
    return (a / a.sum(0, keepdim=True).clamp_min(1e-8)).half(), t.ones(
        len(a), device="cuda"
    )


def extract(x, d):
    batch, h, w, _ = x.shape
    near, far, col, pos = sample(x, SCALES, STEPS)
    flip = flip_idx()
    votes, ones = weights(h, w)
    n = len(pos)
    assert n == len(votes)
    accum = 0
    for rev in (False, True):
        if rev:
            col = col[:, :, [1, 0, 3, 2], :]
        local = project(near, d["w"][flip] if rev else d["w"], d["b"])
        context = project(far, d["v"][flip] if rev else d["v"], d["r"])
        rgb = (colors(col, pos) - d["off"]) / d["sig"]
        v = t.cat([local, rgb], -1).clamp_(-4, 4)
        lhs = t.cat([v[:, :, :71], v[:, :, :71] ** 2], 2).reshape(-1, 142).half()
        hist = lhs @ d["coef"]
        _weight[(len(lhs),)](hist, d["bias"], ones, hist, K, 1024, 1.6, n, num_warps=4)
        rhs = t.cat(
            [
                votes.expand(batch, -1, -1),
                local[:, :, :14].half(),
                rgb[:, :, :8].half(),
                context[:, :, :10].half(),
                ones.view(1, n, 1).expand(batch, -1, 8).half(),
            ],
            -1,
        )
        accum = accum + t.bmm(
            hist.view(batch, n, K).transpose(1, 2), rhs, out_dtype=t.float32
        )
    grid = accum[:, :, : G * G].transpose(1, 2)
    # No absolute position is used in the appearance control.
    mu = t.cat([d["mu"][:, :14], d["mu"][:, 62:70], d["mu"][:, 80:90]], 1)
    # Recover exact pooled masses using a separate constant channel in the first moment.
    return grid, accum[:, :, G * G :], mu


def signed(x):
    return x.sign() * x.abs().sqrt()


def flatten(x):
    x = x.flatten(1)
    return x / x.norm(dim=1, keepdim=True).clamp_min(1e-8)


def pack(x):
    return (flatten(x) * (24 * x[0].numel() ** 0.5)).round().clamp(-127, 127).to(t.int8)


def transform(grid):
    return (grid / grid.sum(-1, keepdim=True).clamp_min(1e-8)).sqrt()


def learn(grid):
    x = transform(grid).flatten(0, 1)
    mu = x.mean(0)
    z = (x - mu).half()
    cov = t.mm(z.T, z, out_dtype=t.float32) / len(z)
    val, vec = t.linalg.eigh(cov.double())
    axes = vec[:, -C:] / val[-C:].clamp_min(1e-10) ** 0.4
    return dict(mu=mu, axes=axes.float())


def spatial(x):
    # The global outer product is invariant to any permutation of cells.
    mean = x.mean(1, keepdim=True)
    globalpairs = mean.mT @ mean
    u = x - mean
    localpairs = u.mT @ u
    a = u.view(-1, G, G, C)

    def directed(v):
        def offset(i):
            r = v[:, :-i].flatten(1, 2)
            s = v[:, i:].flatten(1, 2)
            return r.mT @ s

        return offset(1) + 0.7 * offset(2)

    above = directed(a)
    # Treat left and right as interchangeable, preserving center-to-edge order.
    right = a.transpose(1, 2)
    inward = t.cat([right[:, : G // 2], right[:, G // 2 :].flip(1)], 2)
    across = directed(inward)
    return [globalpairs, localpairs, above, across]


def encode(x, d, axes):
    grid, resid, mu = extract(x, d)
    feature = signed(
        (resid[:, :, :32] - resid[:, :, 32:33] * mu) / d["prior"].sqrt()[None, :, None]
    )
    cells = (transform(grid) - axes["mu"]) @ axes["axes"]
    return t.cat([pack(feature)] + [pack(signed(u)) for u in spatial(cells)], 1)


def fit(d):
    from photos import read, rectangle, decode
    from concurrent.futures import ThreadPoolExecutor
    from collections import defaultdict

    def readset(i):
        rows = split(i)[0][:32]
        return [rectangle(decode(raw), 288) for _, raw, _ in read(i, set(rows))]

    g = defaultdict(list)
    data = []
    with ThreadPoolExecutor(6) as pool:
        for items in pool.map(readset, order[:64]):
            for img in items:
                g[img.shape].append(img)
                if len(g[img.shape]) == 32:
                    data.append(
                        extract(
                            t.as_tensor(np.stack(g.pop(img.shape)), device="cuda"), d
                        )[0]
                    )
    for items in g.values():
        data.append(extract(t.as_tensor(np.stack(items), device="cuda"), d)[0])
    grid = t.cat(data)
    assert len(grid) == 2048
    axes = learn(grid)
    t.save(axes, "layout_axes.pt")
    log("learned", grid.shape)
    return axes


def check(d, axes):
    x = t.randn(8, 64, C, device="cuda")
    y = x.view(-1, G, G, C)
    a = spatial(x)
    b = spatial(x[:, t.randperm(64)])
    c = spatial(y.flip(2).reshape_as(x))
    e = spatial(y.flip(1).reshape_as(x))

    def err(q, r):
        return float((q - r).norm() / q.norm())

    diffs = [err(q, r) for q, r in zip(a, b)]
    mirrors = [err(q, r) for q, r in zip(a, c)]
    log("permuted", diffs, "mirrored", mirrors, "vertical reversal", err(e[2], a[2].mT))
    assert (
        max(diffs[:2] + mirrors + [err(e[2], a[2].mT)]) < 0.002 and min(diffs[2:]) > 0.5
    )
    for w in [288, 336, 384, 432]:
        x = t.randint(0, 256, (32, 288, w, 3), device="cuda", dtype=t.uint8)
        z = encode(x, d, axes)
        assert z.shape == (32, sum(widths))
        t.cuda.synchronize()
        start = time.time()
        for _ in range(8):
            encode(x, d, axes)
        t.cuda.synchronize()
        log(
            "speed", w, 256 / (time.time() - start), t.cuda.max_memory_allocated() / 1e9
        )


def observe(d, axes, ids):
    out.mkdir(exist_ok=True)
    start = time.time()
    n = 0
    for j, i in enumerate(ids):
        if (out / f"{i}.ok").exists():
            continue
        z = t.empty(shards[i][1], sum(widths), device="cuda", dtype=t.int8)
        y = np.full(len(z), -1, dtype=np.int16)
        for idx, x, labels in prefetch(files(i, 288, 20)):
            a = t.as_tensor(x, device="cuda")
            for s in range(0, len(a), 32):
                z[idx[s : s + 32]] = encode(a[s : s + 32], d, axes)
            y[idx] = labels
        assert y.min() >= 0 and z.float().norm(dim=1).min() > 100
        np.save(out / f"{i}x.npy", z.cpu().numpy())
        np.save(out / f"{i}y.npy", y)
        (out / f"{i}.ok").write_text("done")
        n += len(y)
        log("observed", i, j + 1, n, round(n / (time.time() - start), 1))


if __name__ == "__main__":
    d = t.load("code.pt", weights_only=True, map_location="cuda")
    if "fit" in sys.argv:
        axes = fit(d)
    else:
        axes = t.load("layout_axes.pt", weights_only=True, map_location="cuda")
    if "check" in sys.argv:
        check(d, axes)
    if "train" in sys.argv:
        observe(d, axes, order)
    if "val" in sys.argv:
        observe(d, axes, range(310, 324))
