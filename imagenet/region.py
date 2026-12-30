"""Single-pass regional histograms for the existing model and new part templates."""

from functools import lru_cache
import torch as t
from features import sample, flip_idx, project, colors, _weight

SCALES = (288, 204, 144, 102, 72, 51, 36)
STEPS = (3, 2, 2, 1, 1, 1, 1)
G = 8
C = 128
K = 992
A = K * 32
P = C * C
names = ["appearance", "unordered", "local", "vertical", "horizontal"]
widths = [A, P, P, P, P]


@lru_cache(None)
def weights(h, w, side=8):
    G = side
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
    fine, _ = weights(h, w, 12)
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
                fine.expand(batch, -1, -1),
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
    return grid, accum[:, :, 64:104], mu, accum[:, :, 104:].transpose(1, 2)
