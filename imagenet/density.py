"""Additional inference comparison on a fixed development subset."""

import torch as t
from pathlib import Path
import numpy as np
import json
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from photos import read, rectangle, decode
from source import order, split
from features import log, encode, sizes, variants
from observe import pack, prefetch
from systemfit import centered, D
from discriminate import unpack
from refine import hits, predict_scores


def part(j):
    i = order[j]
    ids = np.concatenate(split(i)[1:])
    ix = {a: k + j * 128 for k, a in enumerate(ids)}
    return [(ix[n], rectangle(decode(buf), 480), y) for n, buf, y in read(i, ix)]


def batches(m):
    groups = defaultdict(list)
    with ThreadPoolExecutor(10) as ex:
        for items in ex.map(part, range(m)):
            for n, img, y in items:
                g = groups[img.shape]
                g.append((n, img, y))
                if len(g) == 16:
                    yield pack(groups.pop(img.shape))
    for g in groups.values():
        yield pack(g)


def load(prefix):
    h = t.load(prefix + "-head.pt", weights_only=True, map_location="cuda")
    post = t.load(prefix + "-post.pt", weights_only=True, map_location="cuda")
    post["choice"] = json.load(open("refined.json"))["choice"]
    return h["mean"], unpack(h).half(), post


def scores(x, mu, w):
    return t.cat(
        [t.mm(centered(a.cuda(), mu), w, out_dtype=t.float32) for a in x.split(1024)]
    )


def test(m=160):
    d = t.load("code.pt", weights_only=True, map_location="cuda")
    mu, w, post = load("dev")
    y = t.full((m * 128,), -1, device="cuda", dtype=t.long)
    z = t.empty((m * 128, D), device="cuda", dtype=t.int8)
    for j, (idx, img, l) in enumerate(prefetch(batches(m))):
        a = t.as_tensor(img, device="cuda")
        y[idx] = t.as_tensor(l, device="cuda", dtype=t.long)
        for k in range(0, len(a), 8):
            z[idx[k : k + 8]] = encode(a[k : k + 8], d, sizes, variants["dense"])
        if j % 160 == 0:
            log("density", j)
    assert int(y.min()) >= 0
    prior = t.from_file("hold.i8", shared=True, size=m * 128 * D, dtype=t.int8).view(
        -1, D
    )
    orig = scores(prior, mu, w)
    new = scores(z, mu, w)
    development = t.arange(len(y), device="cuda") % 128 < 80

    def stats(a, mask):
        return hits(predict_scores((1 - a) * orig[mask] + a * new[mask], post), y[mask])

    trials = [[a, *stats(a, development)] for a in [0, 0.5, 0.75, 1]]
    best = max(trials, key=lambda x: x[1])
    opt = best[0] if best[1] > trials[0][1] + 10 else 0
    Path("density.json").write_text(
        json.dumps(dict(shards=m, trials=trials, weight=opt))
    )
    log("dense chosen", trials, opt)
    log("confirmation", stats(0, ~development), stats(opt, ~development))


if __name__ == "__main__":
    test()
