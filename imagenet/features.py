"""Multiscale local measurements, independent context PCA and diagonal mixture."""

import time, math
from functools import lru_cache
import torch as t
import numpy as np

t.set_grad_enabled(False)
t.backends.cuda.matmul.allow_tf32 = True
t.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
t.set_num_threads(3)
start = time.time()


def log(*v):
    print(round(time.time() - start, 2), *v, flush=True)


@lru_cache(None)
def resampler(n, m, scale):
    # A triangle centered at each output sample. Center unused source margins.
    i = t.arange(m, device="cuda").float() - (m - 1) / 2
    j = t.arange(n, device="cuda").float() - (n - 1) / 2
    w = (scale - (i[:, None] * scale - j).abs()).relu()
    return (w / w.sum(1, True)).half()


def apply(x, r, c):
    b, h, w, d = x.shape
    x = t.matmul(r, x.reshape(b, h, -1))
    x = x.view(b * len(r), w, d).transpose(1, 2).contiguous().view(-1, w)
    x = x @ c.T
    return x.view(b, len(r), d, len(c)).transpose(2, 3).contiguous()


@lru_cache(None)
def soften(n):
    i = t.arange(n, device="cuda")
    a = (2.25 - (i[:, None] - i).abs()).relu()
    return (a / a.sum(1, True)).half()


import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _hist(X, Y, H: tl.constexpr, W: tl.constexpr, N, B: tl.constexpr):
    j = tl.program_id(0) * B + tl.arange(0, B)
    mask = j < N
    x = j % W
    y = (j // W) % H
    left = 3 * tl.maximum(j - 1, 0)
    right = 3 * tl.minimum(j + 1, N - 1)
    up = 3 * tl.maximum(j - W, 0)
    down = 3 * tl.minimum(j + W, N - 1)
    r = tl.load(X + j * 3, mask, 0.0)
    g = tl.load(X + j * 3 + 1, mask, 0.0)
    b = tl.load(X + j * 3 + 2, mask, 0.0)
    l = (
        tl.load(X + left, mask, 0.0).to(tl.float32)
        + tl.load(X + left + 1, mask, 0.0)
        + tl.load(X + left + 2, mask, 0.0)
    )
    a = (
        tl.load(X + right, mask, 0.0).to(tl.float32)
        + tl.load(X + right + 1, mask, 0.0)
        + tl.load(X + right + 2, mask, 0.0)
    )
    u = (
        tl.load(X + up, mask, 0.0).to(tl.float32)
        + tl.load(X + up + 1, mask, 0.0)
        + tl.load(X + up + 2, mask, 0.0)
    )
    v = (
        tl.load(X + down, mask, 0.0).to(tl.float32)
        + tl.load(X + down + 1, mask, 0.0)
        + tl.load(X + down + 2, mask, 0.0)
    )
    dx = tl.where((x > 0) & (x < W - 1), (a - l) / 3.0, 0.0)
    dy = tl.where((y > 0) & (y < H - 1), (v - u) / 3.0, 0.0)
    mag = tl.sqrt(dx * dx + dy * dy)
    phase = libdevice.atan2(dy, dx) * 1.273239544735 + 8.0
    i = phase.to(tl.int32)
    f = (phase - i) * mag
    for k in tl.static_range(8):
        value = tl.where(i % 8 == k, mag - f, tl.where((i + 1) % 8 == k, f, 0.0))
        tl.store(Y + j * 11 + k, value, mask)
    tl.store(Y + j * 11 + 8, r, mask)
    tl.store(Y + j * 11 + 9, g, mask)
    tl.store(Y + j * 11 + 10, b, mask)


def bins(x):
    b, h, w, _ = x.shape
    ans = t.empty((b, h, w, 11), device=x.device, dtype=t.half)
    _hist[(triton.cdiv(b * h * w, 256),)](x.contiguous(), ans, h, w, b * h * w, 256)
    return ans


@lru_cache(None)
def indices(h, w, step):
    # Use the same centers for the 4x4 local cells and a neighborhood 3x wider.
    def line(n):
        pos = t.arange(0, n - 3, step, device="cuda")
        loc = t.arange(4, device="cuda")
        return (
            (pos + 2) / n - 0.5,
            pos[:, None] + loc,
            (pos[:, None] - 3 + 3 * loc).clamp(0, n - 1),
        )

    y, iy, oy = line(h)
    x, ix, ox = line(w)

    def grid(a, b):
        return (a[:, None, :, None] * w + b[None, :, None, :]).reshape(-1)

    Y, X = t.meshgrid(y, x, indexing="ij")
    return grid(iy, ix), grid(oy, ox), X.flatten(), Y.flatten()


def sample(img, levels, steps):
    n, h, w, _ = img.shape
    source = img.half()
    near = []
    far = []
    rgb = []
    xyz = []
    for z, step in zip(levels, steps):
        s = min(h, w) / z
        a = int(h / s + 1e-5) // 3
        b = int(w / s + 1e-5) // 3
        view = (
            source
            if (3 * a, 3 * b) == (h, w)
            else apply(source, resampler(h, a * 3, s), resampler(w, b * 3, s))
        )
        cell = apply(bins(view), resampler(a * 3, a, 3), resampler(b * 3, b, 3))
        ii, jj, x, y = indices(a, b, step)
        f = cell.flatten(1, 2).index_select(1, ii).view(n, -1, 4, 4, 11)
        near.append(f[..., :8].flatten(2))
        rgb.append(
            f[..., 8:].reshape(n, -1, 2, 2, 2, 2, 3).mean((3, 5)).reshape(n, -1, 4, 3)
        )
        ctx = apply(cell[..., :8].contiguous(), soften(a), soften(b))
        far.append(ctx.flatten(1, 2).index_select(1, jj).reshape(n, -1, 128))
        xyz.append(
            t.stack([8 * x.abs() - 1, 4 * y, t.full_like(x, math.log2(z / 144))], 1)
        )

    def root(vals):
        q = t.cat(vals, 1)
        return (q / (q.sum(-1, True) + 32)).sqrt()

    return root(near), root(far), t.cat(rgb, 1).float(), t.cat(xyz)


def colors(q, p):
    r, g, b = q.unbind(-1)
    luma = t.stack([(r + g + b) / 3, (r - g) * 2, (r + g - 2 * b) * 0.75], -1)
    avg = luma.mean(-2)
    a, b, c, d = luma.unbind(-2)
    return t.cat(
        [
            avg / 50,
            (a + b - c - d) / 48,
            (a + c - b - d) / 48,
            (a + d - b - c) / 48,
            (avg - avg.mean(1, True)) / 50,
            p.expand(len(q), -1, -1),
        ],
        -1,
    )


@lru_cache(None)
def flip_idx():
    # y stays in place, x reverses, and theta goes to pi - theta.
    return (
        t.arange(128, device="cuda")
        .view(4, 4, 8)
        .flip(1)[:, :, [4, 3, 2, 1, 0, 7, 6, 5]]
        .reshape(-1)
    )


def pca(x, d):
    mean = x.float().mean(0)
    a = x.float() - mean
    e, v = t.linalg.eigh((a.T @ a / len(a)).double())
    w = (v[:, -d:] / e[-d:].clamp_min(1e-7).sqrt()).float()
    return w, -mean @ w


def parameters(mu, var, prior):
    co = t.cat([mu / var, -0.5 / var], 1)
    off = prior.log() - 0.5 * (var.log() + mu.square() / var).sum(1)
    return co.T.contiguous().half(), off


def fit_gmm(z, k, niter, em):
    x = z[:, :71].contiguous()
    m = x[t.randperm(len(x), device="cuda")[:k]]
    for rnd in range(niter):
        counts = 0
        total = 0
        for q in x.split(65536):
            j = ((q.half() @ m.T.half()).float() - 0.5 * m.square().sum(1)).argmax(1)
            w = t.zeros((len(q), k), device="cuda", dtype=t.half)
            w.scatter_(1, j[:, None], 1)
            counts = counts + w.float().sum(0)
            total = total + t.mm(w.T, q.half(), out_dtype=t.float32)
        m = t.where((counts > 10)[:, None], total / counts[:, None].clamp_min(1), m)
    log("Lloyd done", len(x))
    var = t.full_like(m, 0.6)
    prior = t.ones_like(m[:, 0]) / k
    for epoch in range(em + 1):
        coef, bias = parameters(m, var, prior)
        counts = 0
        total = 0
        for a in z.split(65536):
            q = a[:, :71]
            q = t.cat([q, q * q], 1).half()
            post = (t.mm(q, coef, out_dtype=t.float32) + bias).softmax(1)
            t0 = a[:, 71:] if epoch == em else a[:, :71]
            counts = counts + post.sum(0)
            total = total + t.mm(
                post.T.half(), t.cat([t0, t0.square()], 1).half(), out_dtype=t.float32
            )
        m1, v1 = (total / counts[:, None].clamp_min(1)).chunk(2, 1)
        v1 = (v1 - m1.square()).clamp_min(0.14)
        if epoch == em:
            break
        m, var = m1, v1
        prior = counts.clamp_min(0.01) / counts.clamp_min(0.01).sum()
    log("EM done", int((counts > 10).sum()))
    return dict(
        coef=coef, bias=bias, mu=t.cat([m, m1], 1), var=t.cat([var, v1], 1), prior=prior
    )


def learn(n=32768, k=992, quick=False):
    t.manual_seed(508)
    a = np.load("sample.npy", mmap_mode="c").reshape(-1, 288, 288, 3)
    ix = np.random.default_rng(509).permutation(len(a) if not quick else n)[:n]
    raw = []
    for i in range(0, n, 32):
        inp = t.as_tensor(a[ix[i : i + 32]], device="cuda")
        h, f, c, p = sample(inp, [288, 204, 144, 102, 72, 51, 36], [1] * 7)
        j = t.randint(len(p), (len(inp), 144), device="cuda")
        u = t.arange(len(inp), device="cuda")[:, None]
        raw.append((h[u, j].flatten(0, 1), f[u, j].flatten(0, 1), c[u, j], p[j]))
        if i % 4096 == 0:
            log("patches", i)
    h, f, c, p = [t.cat(v) for v in zip(*raw)]
    del raw
    idx = flip_idx()
    h[::2] = h[::2][:, idx]
    f[::2] = f[::2][:, idx]
    c[:, ::2] = c[:, ::2, :][:, :, [1, 0, 3, 2]]
    # For dictionary construction, each patch is centered against the sample from its photograph.
    col = colors(c, p).flatten(0, 1)
    w, b = pca(h, 62)
    v, r = pca(f, 40)
    off = col.mean(0)
    sig = col.std(0).clamp_min(0.2)
    z = t.cat(
        [
            t.mm(h, w.half(), out_dtype=t.float32) + b,
            (col - off) / sig,
            t.mm(f, v.half(), out_dtype=t.float32) + r,
        ],
        1,
    ).clamp_(-4, 4)
    out = fit_gmm(z, k, 3 if quick else 9, 3 if quick else 15)
    out.update(w=w, b=b, v=v, r=r, off=off, sig=sig)
    assert all(x.isfinite().all() for x in out.values())
    return out


import triton
import triton.language as tl


@triton.jit
def _weight(
    X,
    BIAS,
    CENTER,
    OUT,
    K: tl.constexpr,
    WIDTH: tl.constexpr,
    TEMP: tl.constexpr,
    NC: tl.constexpr,
):
    i = tl.program_id(0)
    j = tl.arange(0, WIDTH)
    off = i * K + j
    logits = tl.load(X + off, j < K, -float("inf")).to(tl.float32) + tl.load(
        BIAS + j, j < K, 0.0
    )
    p = tl.exp((logits - tl.max(logits, 0)) / TEMP)
    a = tl.load(CENTER + i % NC) / tl.sum(p, 0)
    tl.store(OUT + off, p * a, mask=j < K)


def pool(z, d, weights, temp):
    b, n, zdim = z.shape
    k = len(d["mu"])
    # Pad the rows of the product to 8 for tensor-core instructions.
    q = z[:, :, :71]
    a = t.cat([q, q * q], 2).half().reshape(b * n, 142)
    p = a @ d["coef"]
    _weight[(len(a),)](
        p, d["bias"], weights, p, k, triton.next_power_of_2(k), temp, n, num_warps=4
    )
    p = p.view(b, n, k)
    rhs = t.cat([z, z * z], -1).half()
    return t.bmm(p.transpose(1, 2), rhs, out_dtype=t.float32), p.sum(1, dtype=t.float32)


def project(x, w, b):
    return (x.flatten(0, 1) @ w.half()).view(len(x), x.shape[1], -1).float() + b


def encode(im, d, levels, steps, temp=1.6):
    h, f, c, p = sample(im, levels, steps)
    flip = flip_idx()
    rad = t.maximum(p[:, 0] * 0.25 + 0.25, p[:, 1].abs() * 0.5)
    weights = (1.6 - rad).square().contiguous()
    stat = mass = 0
    for rev in range(2):
        if rev:
            c = c.view(*c.shape[:2], 2, 2, 3).flip(-2).view_as(c)
        a = project(h, d["w"][flip] if rev else d["w"], d["b"])
        b = project(f, d["v"][flip] if rev else d["v"], d["r"])
        col = (colors(c, p) - d["off"]) / d["sig"]
        z = t.cat([a, col, b], -1).clamp_(-4, 4)
        sums, cnt = pool(z, d, weights, temp)
        stat += sums
        mass += cnt
    m = mass.unsqueeze(-1)
    mu, v = d["mu"], d["var"]
    ex, ex2 = stat.chunk(2, 2)
    prob = d["prior"][None, :, None]
    u = t.cat(
        [
            m - 2 * len(p) * prob,
            (ex - mu * m) * v.rsqrt(),
            (ex2 - 2 * mu * ex + m * (mu.square() - v)) * (0.70710678 / v),
        ],
        -1,
    )
    u = u / prob.sqrt()
    u = u.sign() * u.abs().sqrt()
    u = (u / u.norm(dim=2, keepdim=True).clamp_min(1e-7).sqrt()).flatten(1)
    return (
        (u * (16 * math.sqrt(u.shape[1])) / u.norm(dim=1, keepdim=True).clamp_min(1e-7))
        .round()
        .clamp(-127, 127)
        .to(t.int8)
    )


sizes = [480, 384, 288, 204, 144, 102, 72, 51, 36]
variants = {
    "dense": [1] * 9,
    "mid": [2, 2, 2] + [1] * 6,
    "fast": [3, 3, 3, 2, 2, 1, 1, 1, 1],
    "fast2": [4, 4, 3, 2, 2, 2, 1, 1, 1],
    "skip": [3, 3, 3, 3, 2, 2, 2, 1, 1],
}
variants.update(balanced=[2, 2, 2, 2, 2, 1, 1, 1, 1], low=[2, 2, 1, 1, 1, 1, 1])
if __name__ == "__main__":
    import sys

    if sys.argv[1] == "quick":
        d = learn(1024, 992, True)
        t.save(d, "quick.pt")
    elif sys.argv[1] == "fit":
        d = learn()
        t.save(d, "code.pt")
        log("saved")
        sys.exit()
    else:
        d = t.load("quick.pt", weights_only=True)
    im = t.randint(0, 255, (32, 480, 640, 3), device="cuda", dtype=t.uint8)
    for key in ["fast", "mid", "dense", "fast2", "skip"]:
        bs = {"fast": 24, "mid": 12, "dense": 6, "fast2": 32, "skip": 32}[key]
        for rep in range(2):
            t.cuda.synchronize()
            begin = time.time()
            for j in range(6):
                ans = encode(im[:bs], d, sizes, variants[key])
            t.cuda.synchronize()
            log(
                key,
                bs,
                round(6 * bs / (time.time() - begin), 1),
                round(float(ans.float().std()), 2),
                round(t.cuda.max_memory_allocated() / 1e9, 2),
            )
