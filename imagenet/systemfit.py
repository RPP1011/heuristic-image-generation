"""Sufficient statistics and reusable Cholesky factors for the 239k-column system."""

import time, gc
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import numpy as np
import torch as t
from source import order, split, shards
from features import log

root = Path("bank")
D = 239072
B = 14944
SIZE = B * 16


def ready(i):
    while not (root / f"{i}.ok").exists():
        time.sleep(2)


def host(i):
    ready(i)
    return (i, np.load(root / f"{i}x.npy"), np.load(root / f"{i}y.npy"))


def readall(ids=order):
    with ThreadPoolExecutor(4) as pool:
        jobs = deque()
        for i in list(ids) + [None] * 4:
            if i is not None:
                jobs.append(pool.submit(host, i))
            if len(jobs) > 4 or i is None:
                ix, x, y = jobs.popleft().result()
                yield (
                    ix,
                    t.as_tensor(x, device="cuda"),
                    t.as_tensor(y, device="cuda", dtype=t.long),
                )


def centered(x, mean):
    z = x.float() - mean
    return (z / z.norm(dim=1, keepdim=True).clamp_min(1e-7)).half()


def getmean():
    total = np.zeros(D, np.float64)
    count = 0
    for i in order:
        ready(i)
        total += np.load(root / f"{i}s.npy")
        count += shards[i][1] - 128
    return t.as_tensor(total / count, device="cuda", dtype=t.float32)


class Matrix:
    def __init__(self, size=SIZE, b=B, cols=1000):
        self.n = size // b
        self.b = b
        self.width = size
        self.keys = [(i, j) for i in range(self.n) for j in range(i + 1)]
        self.g = {}
        self.sums = t.zeros((size, cols), device="cuda")
        self.count = t.zeros(cols, device="cuda")
        self.queue = [t.cuda.Stream() for _ in range(3)]
        self.buff = []

    def gram(self, x, y):
        assert x.shape == (len(y), self.width) and x.dtype == t.half
        self.count += t.bincount(y, minlength=len(self.count))
        for z, r in zip(x.split(2048), y.split(2048)):
            self.sums.T.index_add_(0, r, z.float())
        # Three streams overlap CPU-backed matrix tiles and GPU products.
        if not self.buff:
            self.buff = [t.empty((self.b, self.b), device="cuda") for _ in self.queue]
        segments = x.split(self.b, 1)
        t.cuda.synchronize()
        for q, (i, j) in enumerate(self.keys):
            r = q % len(self.queue)
            acc = self.buff[r]
            with t.cuda.stream(self.queue[r]):
                if (i, j) in self.g:
                    acc.copy_(self.g[i, j], non_blocking=True)
                else:
                    self.g[i, j] = t.empty_like(acc, device="cpu", pin_memory=True)
                    acc.zero_()
                # PyTorch 2.8 permits fp32 output with fp16 inputs.
                p = t.mm(segments[i].T, segments[j], out_dtype=t.float32)
                acc.add_(p)
                self.g[i, j].copy_(acc, non_blocking=True)
                del p
        t.cuda.synchronize()

    def factor(self, ridge=8.0, exponent=0.75):
        self.buff.clear()
        t.cuda.empty_cache()
        assert self.count.min() > 0
        diag = t.cat(
            [self.g[j, j].diagonal().contiguous().cuda() for j in range(self.n)]
        )
        ratio = (self.sums.square() / self.count).sum(1) / diag.clamp_min(1e-8)
        self.diag = ridge * (ratio / ratio.median()).clamp(0.3, 5).pow(-exponent)
        self.L = {}
        # Left-looking factorization with CPU-backed blocks and FP32 accumulation.
        for j in range(self.n):
            for i in range(j, self.n):
                u = self.g[i, j].cuda()
                for k in range(j):
                    a = self.L[i, k].cuda()
                    b = a if i == j else self.L[j, k].cuda()
                    u.addmm_(a, b.T, alpha=-1)
                    del a, b
                if i == j:
                    u.diagonal().add_(self.diag.split(self.b)[j])
                    base = t.linalg.cholesky(u)
                    self.L[j, j] = base.cpu()
                else:
                    col = t.linalg.solve_triangular(base.T, u, upper=True, left=False)
                    self.L[i, j] = col.cpu()
                    del col
                del u
            del base
            log("factor", j + 1)

    def solve(self, v):
        r = v.contiguous().clone().split(self.b)
        for j in range(self.n):
            a = self.L[j, j].cuda()
            t.linalg.solve_triangular(a, r[j], upper=False, out=r[j])
            del a
            for i in range(j + 1, self.n):
                r[i].addmm_(self.L[i, j].cuda(), r[j], alpha=-1)
        for j in reversed(range(self.n)):
            a = self.L[j, j].cuda()
            t.linalg.solve_triangular(a.T, r[j], upper=True, out=r[j])
            del a
            for i in range(j):
                r[i].addmm_(self.L[j, i].cuda().T, r[j], alpha=-1)
        return t.cat(r)

    def residual(self, w):
        ans = w * self.diag[:, None] - self.sums
        blocks = ans.split(self.b)
        v = w.split(self.b)
        for i, j in self.keys:
            a = self.g[i, j].cuda()
            blocks[i].addmm_(a, v[j])
            if i != j:
                blocks[j].addmm_(a.T, v[i])
            del a
        return float(ans.norm() / self.sums.norm())

    def release(self):
        del self.L
        gc.collect()
        t.cuda.empty_cache()


def gram(matrix, mean):
    held = t.from_file("hold.i8", shared=True, size=39680 * D, dtype=t.int8).view(
        310, 128, D
    )
    labels = []
    limit = 24
    acc = t.empty((limit * 4005, SIZE), dtype=t.half, device="cuda")
    acc[:, D:] = 0
    labs = t.empty(len(acc), dtype=t.long, device="cuda")
    pos = 0
    for j, (i, x, y) in enumerate(readall()):
        a, h, c = split(i)
        q = np.concatenate([h, c])
        held[j].copy_(x[q])
        labels.append(y[q])
        for l in range(0, len(a), 1024):
            ids = a[l : l + 1024]
            acc[pos : pos + len(ids), :D] = centered(x[ids], mean)
            labs[pos : pos + len(ids)] = y[ids]
            pos += len(ids)
        del x, y
        if (j + 1) % limit == 0 or j == 309:
            matrix.gram(acc[:pos], labs[:pos])
            log("gram", j + 1, int(matrix.count.sum()))
            pos = 0
    del acc, labs
    return held.view(-1, D), t.cat(labels)


def addheld(matrix, mean, hold, y):
    a = t.zeros((len(y), SIZE), dtype=t.half, device="cuda")
    for p, x in zip(a.split(2048), hold.split(2048)):
        p[:, :D] = centered(x.cuda(), mean)
    matrix.gram(a, y)
    assert int(matrix.count.sum()) == 1281167


def unit_test():
    g = Matrix(1536, 384, 20)
    x = t.randn((4096, 1536), device="cuda").half() / 40
    y = t.arange(len(x), device="cuda") % 20
    for a, b in zip(x.chunk(4), y.chunk(4)):
        g.gram(a, b)
    g.factor()
    w = g.solve(g.sums)
    v = t.linalg.solve(x.double().T @ x.double() + g.diag.diag(), g.sums.double())
    print("relative error", float((w - v).norm() / v.norm()), g.residual(w))
    assert (w - v).norm() / v.norm() < 0.005


if __name__ == "__main__":
    unit_test()
