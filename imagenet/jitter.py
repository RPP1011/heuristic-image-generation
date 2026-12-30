"""Test alternative sampling phases and an extra close view. No change to the trained weights."""

import torch as t
import json
from pathlib import Path
from features import encode, variants, sizes, log
from density import batches, load, scores, D
from observe import prefetch
from refine import predict_scores, hits


def alter(x, kind):
    if kind == 1:
        a = x.roll((1, 1), (1, 2))
        a[:, 0] = a[:, 1]
        a[:, :, 0] = a[:, :, 1]
        return a
    if kind == 2:
        _, h, w, _ = x.shape
        r, c = h // 18, w // 18
        small = x[:, r:-r, c:-c].permute(0, 3, 1, 2).float()
        return (
            t.ops.aten.upsample_bilinear2d.default(small, [h, w], False)
            .round()
            .byte()
            .permute(0, 2, 3, 1)
            .contiguous()
        )
    return x


def encode_one(x, k, d):
    return encode(alter(x, k), d, sizes, variants["mid"])


def tune(m=128):
    d = t.load("code.pt", weights_only=True, map_location="cuda")
    mu, w, p = load("dev")
    y = t.full((m * 128,), -1, device="cuda", dtype=t.long)
    z = t.empty((2, m * 128, D), device="cuda", dtype=t.int8)
    for j, (idx, img, l) in enumerate(prefetch(batches(m))):
        x = t.as_tensor(img, device="cuda")
        y[idx] = t.as_tensor(l, device="cuda", dtype=t.long)
        for k in [1, 2]:
            z[k - 1, idx] = encode_one(x, k, d)
        if j % 160 == 0:
            log("jitter", j)
    assert int(y.min()) >= 0
    prior = t.from_file("hold.i8", shared=True, size=m * 128 * D, dtype=t.int8).view(
        -1, D
    )
    orig = scores(prior, mu, w)
    u, v = [scores(a, mu, w) for a in z]
    mask = t.arange(len(y), device="cuda") % 128 < 80

    def stats(a, b, sel):
        s = (1 - a - b) * orig[sel] + a * u[sel] + b * v[sel]
        return hits(predict_scores(s, p), y[sel])

    trials = [
        [a, b, *stats(a, b, mask)]
        for a in [0, 0.2, 0.33, 0.4, 0.5]
        for b in [0, 0.15, 0.25, 0.33, 0.4, 0.5]
        if a + b <= 0.8
    ]
    best = max(trials, key=lambda x: x[2])
    opt = best[:2] if best[2] > trials[0][2] + 10 else [0, 0]
    Path("jitter.json").write_text(
        json.dumps(dict(shards=m, trials=trials, weights=opt))
    )
    log("chosen", trials[0], best, opt)
    log("confirmation", stats(0, 0, ~mask), stats(*opt, ~mask))


if __name__ == "__main__":
    tune()
