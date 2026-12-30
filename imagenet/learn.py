"""Fit statistical classifiers on observed training features. No validation inputs."""

import gc, json, sys, os
from pathlib import Path
import torch as t
from features import log
from systemfit import Matrix, gram, addheld, centered, getmean, D
from discriminate import (
    adjust,
    score_train,
    patterns,
    constraints,
    woodbury,
    dispersion,
    corrected,
    pack,
    unpack,
)
from condition import fit, terms, rank


def hits(z, y):
    b = z.topk(5, 1).indices == y[:, None]
    return [int(b[:, 0].sum()), int(b.any(1).sum())]


def release():
    gc.collect()
    t.cuda.empty_cache()


def save(obj, f):
    p = Path(f)
    t.save(obj, p.with_suffix(".partial"))
    p.with_suffix(".partial").replace(p)


def test_scores(hold, mean, w):
    mat = w[:D].half()
    return t.cat(
        [
            t.mm(centered(x.cuda(), mean), mat, out_dtype=t.float32)
            for x in hold.split(2048)
        ]
    )


def quality(w, S, q, coef, diag, count):
    # Negative response scale estimate, for preliminary comparison of ridge penalties.
    score = (w * S).sum(0)
    energy = score - (w.square() * diag[:, None]).sum(0)
    if coef is not None:
        for n, a in enumerate(q.split(1000, 1)):
            energy -= (a * w).sum(0) * coef[:, n]
    return ((energy - score.square() / count).clamp_min(1e-7) / count.sum()).sqrt()


def candidates(w, q, v, g, hold, mean, y):
    dev = (t.arange(len(y), device=y.device) % 128) < 80
    outcomes = []
    best = -1
    choices = [
        [0, 0, 0, 0, 0],
        [45, 45, 45, 0, 0],
        [0, 0, 0, 18, 7],
        [45, 45, 45, 18, 7],
        [45, 45, 45, 28, 11],
        [18, 18, 18, 18, 7],
        [60, 60, 60, 12, 4],
    ]
    # Evaluate head settings on a device copy of just the development split.
    hd = hold[dev.cpu()].cuda()
    u = t.cat([centered(x, mean) for x in hd.split(1024)])
    del hd
    for recipe in choices:
        wi, coeff = woodbury(w, q, v, recipe)
        gain = quality(wi, g.sums, q, coeff, g.diag, g.count)
        out = t.mm(u, wi[:D].half(), out_dtype=t.float32)
        score = hits(out / gain.pow(1.35), y[dev])
        outcomes.append([recipe, *score])
        if score[0] > best:
            best = score[0]
            opt = recipe
    log("head comparison", outcomes)
    return opt, outcomes


def solve(g, mean, hold, labels, final=False):
    status = "full" if final else "dev"
    opts = json.load(open("frozen.json")) if final else {}
    g.factor()
    base = g.solve(g.sums)
    log("ridge solved", status)
    if not final:
        err = g.residual(base)
        log("relative residual", err)
        assert err < 0.01
        opts["relative_residual"] = err
    w0 = adjust(base, g)
    a, y = score_train(mean, final, w0)
    log("competition", len(y))
    pos, idx = patterns(a, y)
    del a, w0
    release()
    q, v, stats, lev = constraints(mean, final, g, y, pos, idx)
    g.release()
    del pos
    if not final:
        opts["penalty"], opts["heads"] = candidates(base, q, v, g, hold, mean, labels)
    w, coef = woodbury(base, q, v, opts["penalty"])
    del q, v, base
    release()
    state = pack(w)
    direction = unpack(state)
    log("packed", float((direction - w[:D]).norm() / w.norm()))
    del w
    # The same four-bit coefficients used at inference drive the calibration.
    save(dict(mean=mean, **state), status + "-head.pt")
    z, y2 = score_train(mean, final, direction)
    assert t.equal(y, y2)
    std = dispersion(z, y)
    corrected(z, y, idx, stats, coef, lev)
    del idx, coef, stats
    log("response", float(std.min()), float(std.max()))
    post = fit(z, y, std)
    del z
    release()
    if not final:
        test = test_scores(hold, mean, direction)
        dev = t.arange(len(labels), device="cuda") % 128 < 80
        b, d = terms(test, post, 40)
        top = b.topk(40, 1).indices
        log("base", hits(b[dev], labels[dev]))
        opts["before"] = hits(b[dev], labels[dev])
        trials = []
        best = -1
        for n in [10, 25, 40]:
            at = top[:, :n]
            r = t.zeros_like(d).scatter_(1, at, d.gather(1, at))
            for alpha in [0.25, 0.5, 0.75, 1.0]:
                for eta in [0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5]:
                    adjusted = b[dev] - alpha * post["freq"] + eta * r[dev]
                    h = hits(adjusted, labels[dev])
                    trials.append([n, alpha, eta, *h])
                    if h[0] > best:
                        opts.update(top=n, alpha=alpha, eta=eta)
                        best = h[0]
        opts.update(trials=trials)
        Path("frozen.json").write_text(json.dumps(opts, indent=1))
        log("selected", opts["top"], opts["alpha"], opts["eta"], best)
    post.update({k: opts[k] for k in ["top", "alpha", "eta"]})
    save(post, status + "-post.pt")
    if not final:
        ans = rank(test, post)
        results = dict(
            development=hits(ans[dev], labels[dev]),
            confirmation=hits(ans[~dev], labels[~dev]),
            before=hits(b[~dev], labels[~dev]),
        )
        Path("checks.json").write_text(json.dumps(results))
        log("holdout", results)
    log("done", status)


def main():
    g = Matrix()
    if "resume" in sys.argv:
        d = t.load("sufficient.pt", weights_only=True, mmap=True, map_location="cpu")
        g.g = d["tiles"]
        g.sums = d["sums"].cuda()
        g.count = d["counts"].cuda()
        mean = d["mean"].cuda()
        y = d["y"].cuda()
        hold = t.from_file(
            "hold.i8", shared=True, size=len(y) * D, dtype=t.int8
        ).reshape(-1, D)
    else:
        mean = getmean()
        log("build covariance")
        hold, y = gram(g, mean)
        log("checkpoint")
        if os.getenv("SAVE_GRAM", "1") == "1":
            save(
                dict(
                    tiles=g.g,
                    sums=g.sums.cpu(),
                    counts=g.count.cpu(),
                    mean=mean.cpu(),
                    y=y.cpu(),
                ),
                "sufficient.pt",
            )
    release()
    log("factor training set")
    if "refit" not in sys.argv:
        solve(g, mean, hold, y, False)
    release()
    log("refit all")
    addheld(g, mean, hold, y)
    release()
    solve(g, mean, None, None, True)
    log("complete")


if __name__ == "__main__":
    main()
