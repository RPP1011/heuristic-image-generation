"""Exercise the same training path with 1,000 synthetic classes and fewer coordinates."""

import torch as t
import systemfit as sf, discriminate as dh, learn as alg, condition
from pathlib import Path
import os

Path("smoke").mkdir(exist_ok=True)
os.chdir("smoke")
dim = 241 * 16
padded = 4096
for m in [sf, dh, alg]:
    m.D = dim
    m.SIZE = padded
t.manual_seed(721)
centers = t.randn(1000, dim, device="cuda") * 2.3


def data(n):
    y = t.arange(n, device="cuda") % 1000
    return (
        (t.randn((n, dim), device="cuda") * 14 + centers[y])
        .round()
        .clamp(-127, 127)
        .to(t.int8),
        y,
    )


X, Y = data(32000)
hold, y = data(8192)


def train(mean, full):
    for a, b in zip(X.split(2048), Y.split(2048)):
        yield sf.centered(a, mean), b
    if full:
        for a, b in zip(hold.split(2048), y.split(2048)):
            yield sf.centered(a, mean), b


dh.train_blocks = train
g = sf.Matrix(padded, 1024)
mean = X.float().mean(0)


def add(a, b):
    z = t.zeros((len(a), padded), device="cuda", dtype=t.half)
    z[:, :dim] = sf.centered(a, mean)
    g.gram(z, b)


add(X, Y)


def fit_small(a, y, std):
    return condition.fit(a, y, std, width=96, rank=16)


alg.fit = fit_small
alg.solve(g, mean, hold.cpu(), y, False)
add(hold, y)
alg.solve(g, mean, None, None, True)
w = dh.unpack(t.load("full-head.pt", weights_only=True))
p = t.load("full-post.pt", weights_only=True)
s = condition.rank(sf.centered(X[:128], mean).float() @ w, p)
assert t.isfinite(s).all()
print("smoke passed")
