"""Paired train-only comparison of sampling density."""

from photos import read, decode, rectangle
from source import order, split
from features import variants, t, log, encode, sizes
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict


def get(i):
    r = split(i)[0][160:352]
    keep = {q: h for h, q in enumerate(r)}
    a = []
    for j, raw, y in read(i, keep):
        a.append((keep[j] >= 128, y, rectangle(decode(raw), 480)))
    return a


def pilot():
    d = t.load("quick.pt", weights_only=True)
    groups = defaultdict(list)
    ys = []
    dev = []
    with ThreadPoolExecutor(12) as ex:
        for rows in ex.map(get, order[:32]):
            for held, y, x in rows:
                groups[x.shape].append((len(ys), x))
                ys.append(y)
                dev.append(held)
    dev = t.tensor(dev, device="cuda")
    y = t.tensor(ys, device="cuda")
    log("proxy loaded", len(y), len(y.unique()), len(y[~dev].unique()))
    for k in ["fast", "balanced", "mid", "dense"]:
        z = t.empty((len(ys), 239072), device="cuda", dtype=t.half)
        bs = {"fast": 32, "balanced": 16, "mid": 16, "dense": 8}[k]
        for shape, g in groups.items():
            for j in range(0, len(g), bs):
                idx, im = zip(*g[j : j + bs])
                x = t.as_tensor(np.stack(im), device="cuda")
                z[list(idx)] = encode(x, d, sizes, variants[k]).half()
        avg = z[~dev].mean(0, dtype=t.float32)
        v = z.float() - avg
        u = (v / v.norm(dim=1, keepdim=True)).half()
        a = u[~dev]
        b = u[dev]
        eye = t.eye(1000, device="cuda")[y[~dev]]
        G = t.mm(a, a.T, out_dtype=t.float32)
        K = t.mm(b, a.T, out_dtype=t.float32)
        measures = []
        for lam in [0.1, 1.0, 8.0]:
            w = t.linalg.solve(G + lam * t.eye(len(a), device="cuda"), eye)
            s = K @ w
            measures.append(int((s.argmax(1) == y[dev]).sum()))
        log(k, measures, len(b))
        del z, v, u, a, b


if __name__ == "__main__":
    pilot()
