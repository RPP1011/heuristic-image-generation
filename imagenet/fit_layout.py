"""Training-only solver for an ordered sequence of feature groups."""

from pathlib import Path
import time, sys, json, os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch as t
from layout import widths, out, log
from source import order, split, shards

blocks = [widths[0] // 2] * 2 + widths[1:]
cuts = [2, 3, 4, 6]
total = sum(widths)
tags = ["appearance", "global", "local", "directional"]


def wait(i):
    while not (out / f"{i}.ok").exists():
        time.sleep(2)


def read(i):
    wait(i)
    return np.load(out / f"{i}x.npy"), np.load(out / f"{i}y.npy")


def center(x, avg):
    return t.cat(
        [
            v / v.norm(dim=1, keepdim=True).clamp_min(1e-7)
            for v in (x.float() - avg).split(widths, 1)
        ],
        1,
    ).half()


def summaries(ids):
    def task(i):
        wait(i)
        path = out / f"{i}sum.npy"
        if not path.exists():
            a = np.load(out / f"{i}x.npy", mmap_mode="r")
            # Subtract the small two-part training holdout.
            b = a.sum(0, dtype=np.int32) - a[np.concatenate(split(i)[1:])].sum(
                0, dtype=np.int32
            )
            np.save(path, b)
        return np.load(path)

    s = np.zeros(total, dtype=np.float64)
    with ThreadPoolExecutor(2) as ex:
        for j, v in enumerate(ex.map(task, ids)):
            s += v
            if j % 25 == 0:
                log("summed", j + 1)
    return s / sum(shards[i][1] - 128 for i in ids)


def stream(ids):
    with ThreadPoolExecutor(4) as ex:
        q = deque()
        for i in list(ids) + [None] * 4:
            if i is not None:
                q.append((i, ex.submit(read, i)))
            if q and (len(q) > 4 or i is None):
                ix, job = q.popleft()
                x, y = job.result()
                yield (
                    ix,
                    t.as_tensor(x, device="cuda"),
                    t.as_tensor(y, device="cuda", dtype=t.long),
                )


class Gram:
    def __init__(self):
        self.g = {}
        self.s = t.zeros(total, 1000, device="cuda")
        self.count = t.zeros(1000, device="cuda")

    def add(self, x, y):
        self.count += t.bincount(y, minlength=1000)
        for a, b in zip(x.split(2048), y.split(2048)):
            self.s.T.index_add_(0, b, a.float())
        parts = x.split(blocks, 1)
        for i, u in enumerate(parts):
            for j, v in enumerate(parts[: i + 1]):
                prod = t.mm(u.T, v, out_dtype=t.float32)
                if (i, j) in self.g:
                    self.g[i, j].add_(prod)
                else:
                    self.g[i, j] = prod
                del prod

    def regularizer(self, penalty):
        diag = t.cat([self.g[j, j].diagonal() for j in range(len(blocks))])
        contrast = (self.s.square() / self.count.clamp_min(1)).sum(1) / diag.clamp_min(
            1e-8
        )
        regs = []
        for d, q in zip(diag.split(widths), contrast.split(widths)):
            regs.append(
                penalty
                * d.mean()
                * (q / q.median().clamp_min(1e-7)).clamp(0.3, 4).pow(-0.7)
            )
        return t.cat(regs)

    def solve(self, penalty, only=None):
        reg = self.regularizer(penalty)
        rhs = self.s.clone().split(blocks)
        factors = {}
        for j in range(len(blocks)):
            for i in range(j, len(blocks)):
                v = self.g[i, j].clone()
                for k in range(j):
                    v.addmm_(factors[i, k], factors[j, k].T, alpha=-1)
                if i == j:
                    v.diagonal().add_(reg.split(blocks)[j])
                    L = t.linalg.cholesky(v)
                    t.linalg.solve_triangular(L, rhs[j], upper=False, out=rhs[j])
                    factors[j, j] = L
                else:
                    col = t.linalg.solve_triangular(L.T, v, upper=True, left=False)
                    factors[i, j] = col
                    rhs[i].addmm_(col, rhs[j], alpha=-1)
                del v
        for n, name in zip(cuts, tags):
            if only and name not in only:
                continue
            work = [r.clone() for r in rhs[:n]]
            for j in reversed(range(n)):
                t.linalg.solve_triangular(
                    factors[j, j].T, work[j], upper=True, out=work[j]
                )
                for i in range(j):
                    work[i].addmm_(factors[j, i].T, work[j], alpha=-1)
            w = t.cat(work)
            s = self.s[: len(w)]
            # Recover sum of squares from the normal equations. Remove class means.
            corr = (w * s).sum(0)
            energy = (
                corr
                - (w.square() * reg[: len(w), None]).sum(0)
                - corr.square() / self.count
            )
            std = (energy / self.count.sum()).clamp_min(1e-12).sqrt()
            assert t.isfinite(w).all() and std.min() > 1e-6
            yield name, w, std


def build(g, ids, mu):
    hold = t.from_file(
        "layout_hold.i8", shared=True, size=len(ids) * 128 * total, dtype=t.int8
    ).reshape(-1, total)
    yout = []
    acc = t.empty(4 * 4020, total, device="cuda", dtype=t.half)
    labs = t.empty(len(acc), device="cuda", dtype=t.long)
    pos = 0
    for j, (i, x, y) in enumerate(stream(ids)):
        a, b, c = split(i)
        p = np.concatenate([b, c])
        hold[j * 128 : (j + 1) * 128].copy_(x[p])
        yout.append(y[p])
        for part in range(0, len(a), 1024):
            ix = a[part : part + 1024]
            acc[pos : pos + len(ix)] = center(x[ix], mu)
            labs[pos : pos + len(ix)] = y[ix]
            pos += len(ix)
        if j % 4 == 3 or j == len(ids) - 1:
            g.add(acc[:pos], labs[:pos])
            pos = 0
            if j % 20 == 19 or j == len(ids) - 1:
                log("gram", j + 1, int(g.count.sum()))
    return hold, t.cat(yout)


def hits(scores, y):
    m = scores.topk(5, 1).indices == y[:, None]
    return [int(m[:, 0].sum()), int(m.any(1).sum())]


def scale(w, std, power):
    return w / std * (std.median() / std).pow(power - 1)


def quantize(w):
    # Four bits, one scale per group of 64 inputs and class.
    a = w.reshape(-1, 64, 1000)
    step = a.square().mean(1).clamp_min(1e-16).sqrt() * 0.415
    q = (
        ((a / step[:, None, :]).round().clamp(-7, 7).to(t.int8) + 7)
        .byte()
        .reshape(-1, 1000)
    )
    return {"q": q[::2] | (q[1::2] << 4), "step": step}


def unpack(d):
    q = d["q"]
    a = t.stack([q & 15, q >> 4], 1).reshape(-1, 64, 1000).float() - 7
    return (a * d["step"][:, None, :]).reshape(-1, 1000)


def weights(g, cfg):
    target = cfg["target"]
    delta = t.zeros(total, 1000, device="cuda")
    for name, w, std in g.solve(cfg["penalty"], ["global", target]):
        delta[: len(w)].add_(
            scale(w, std, cfg["power"]), alpha=-1 if name == "global" else 1
        )
    state = quantize(delta)
    log("quantization error", float((unpack(state) - delta).norm() / delta.norm()))
    return state


def trials(g, hold, labels, mu):
    # Separately fit each prefix of the same block Cholesky factorization.
    dev = t.arange(len(labels), device="cuda") % 128 < 80
    x = t.cat([center(a.cuda(), mu) for a in hold.split(1024)])
    xd = x[dev]
    yd = labels[dev]
    grid = []
    leading = None
    for penalty in [0.16, 0.05, 0.48]:
        answers = {}
        for name, w, std in g.solve(penalty):
            raw = t.mm(xd[:, : len(w)], w.half(), out_dtype=t.float32)
            answers[name] = [raw, std]
        for power in [1.0, 1.3, 1.6]:
            scores = {
                name: scale(raw, std, power) for name, (raw, std) in answers.items()
            }
            counts = {k: hits(s, yd) for k, s in scores.items()}
            row = dict(penalty=penalty, power=power, counts=counts)
            grid.append(row)
            if leading is None or counts["global"][0] > leading["counts"]["global"][0]:
                leading = row
        log("ridge", penalty, grid[-2]["counts"])
        del answers, scores
    # Choose the nuisance settings solely on the location-free baseline.
    cfg = dict(penalty=leading["penalty"], power=leading["power"])
    scores = {}
    for name, w, std in g.solve(cfg["penalty"]):
        out = t.mm(x[:, : len(w)], w.half(), out_dtype=t.float32)
        scores[name] = scale(out, std, cfg["power"])
        if name == "directional":
            # Invert the top-bottom order. Transposing the vertical table
            # leaves global, local and edge-to-center correlations unchanged.
            v = widths[-1]
            flip = w.clone()
            flip[-2 * v : -v] = (
                w[-2 * v : -v].reshape(128, 128, 1000).transpose(0, 1).reshape(v, 1000)
            )
            alt = t.mm(x, flip.half(), out_dtype=t.float32)
            upside = scale(alt, std, cfg["power"])
            del flip

    baseline = scores["global"]
    search = []
    for target in ["directional", "local"]:
        delta = scores[target] - baseline
        for alpha in [1.0, 0.75, 1.25, 0.5, 1.5, 0.25, 0.0]:
            h = hits((baseline + alpha * delta)[dev], yd)
            search.append([target, alpha, *h])
    best = max(search, key=lambda r: r[2])
    cfg.update(target=best[0], alpha=best[1])
    # Preserve the primary classifier. At most 0.35 units of conditional evidence
    # are transferred per unit of the secondary classifier's residual score.
    cfg["transfer"] = min(0.35, 0.30 * cfg["alpha"])
    state = weights(g, cfg)
    z = t.mm(x, unpack(state).half(), out_dtype=t.float32)
    scores["selected"] = baseline + cfg["alpha"] * z
    development = {k: hits(s[dev], yd) for k, s in scores.items()}
    rec = dict(choice=cfg, grid=grid, search=search, development=development)
    Path("decisions.json").write_text(json.dumps(rec, indent=2))
    log("frozen", cfg, development)
    # A deliberately reversed vertical relation tests sensitivity to layout.
    scores["reversed"] = upside
    # No confirmation scores have been calculated at this point.
    confirmation = {k: hits(s[~dev], labels[~dev]) for k, s in scores.items()}
    seen = {
        k: s[~dev].topk(5, dim=1).indices.cpu().numpy().astype(np.int16)
        for k, s in scores.items()
    }
    np.savez_compressed(
        "confirmation.npz", truth=labels[~dev].cpu().numpy().astype(np.int16), **seen
    )
    Path("confirm.json").write_text(json.dumps(confirmation, indent=2))
    log("confirmation", confirmation)
    return cfg


def run():
    ids = order
    g = Gram()
    if "resume" in sys.argv:
        snap = t.load("stats.pt", mmap=True, map_location="cpu", weights_only=True)
        g.s = snap["s"].cuda()
        g.count = snap["n"].cuda()
        g.g = {k: v.cuda() for k, v in snap["g"].items()}
        labels, mu = snap["labels"].cuda(), snap["mu"].cuda()
        hold = t.from_file(
            "layout_hold.i8", shared=True, size=len(ids) * 128 * total, dtype=t.int8
        ).view(-1, total)
    else:
        if not Path("mu.npy").exists():
            np.save("mu.npy", summaries(ids))
        mu = t.as_tensor(np.load("mu.npy"), device="cuda", dtype=t.float32)
        log("starting gram")
        hold, labels = build(g, ids, mu)
        assert int(g.count.sum()) == 1241487 and g.count.min() > 0
        if os.getenv("SAVE_LAYOUT", "1") == "1":
            t.save(dict(g=g.g, s=g.s, n=g.count, labels=labels, mu=mu), "tmpstats.pt")
            Path("tmpstats.pt").replace("stats.pt")
            log("saved statistics")
    cfg = trials(g, hold, labels, mu)
    t.cuda.empty_cache()
    for a, y in zip(hold.split(4096), labels.split(4096)):
        g.add(center(a.cuda(), mu), y)
    assert int(g.count.sum()) == 1281167
    log("refitting", int(g.count.sum()))
    data = weights(g, cfg)
    data.update(mu=mu, transfer=cfg["transfer"], widths=widths)
    t.save(data, "layout_tmp.pt")
    Path("layout_tmp.pt").replace("layout.pt")
    log("layout fit complete")


def check():
    global blocks, widths, total
    blocks = [128, 128, 128, 128, 128, 128]
    widths = [256] + [128] * 4
    total = sum(widths)
    t.manual_seed(227)
    g = Gram()
    a = t.randn(8000, total, device="cuda").half()
    y = t.arange(len(a), device="cuda") % 1000
    for u, v in zip(a.chunk(4), y.chunk(4)):
        g.add(u, v)
    for n, (name, w, s) in zip(cuts, g.solve(0.16)):
        x = a[:, : sum(blocks[:n])].double()
        diag = g.regularizer(0.16)[: len(w)]
        ref = t.linalg.solve(x.T @ x + diag.diag(), g.s[: len(w)].double())
        err = float((w - ref).norm() / ref.norm())
        log("relative error", name, err)
        assert err < 0.005
    q = weights(g, dict(power=1.3, target="directional", penalty=0.16))
    assert t.isfinite(unpack(q)).all()


if __name__ == "__main__":
    if "check" in sys.argv:
        check()
    else:
        run()
