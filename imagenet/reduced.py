"""Repeat the comparison without the extra global outer product."""

import json
from pathlib import Path
import torch as t
import numpy as np
import fit_layout as f
from fit_layout import scale, log, hits, quantize, unpack, center


class Reduced(f.Gram):
    def regularizer(self, pair):
        reg = super().regularizer(pair[0])
        reg[f.widths[0] :] *= pair[1]
        return reg


def subset(x):
    return t.cat([x[..., :31744], x[..., 31744 + 16384 :]], -1)


def build_model(g, cfg):
    wout = t.zeros(f.total, 1000, device="cuda")
    for name, w, s in g.solve(cfg["penalty"], ["appearance", cfg["target"]]):
        wout[: len(w)].add_(
            scale(w, s, cfg["power"]), alpha=-1 if name == "appearance" else 1
        )
    return quantize(wout)


def select(g, h, y, mu):
    xd = t.cat([center(subset(z.cuda()), mu) for z in h.split(1024)])
    dev = t.arange(len(y), device="cuda") % 128 < 80
    x = xd[dev]
    yd = y[dev]
    control = []
    for ridge in [0.16, 0.05, 0.48]:
        for name, w, s in g.solve([ridge, 1], ["appearance"]):
            direct = t.mm(x[:, : len(w)], w.half(), out_dtype=t.float32)
            for power in [1.0, 1.3, 1.6]:
                control.append([ridge, power, *hits(scale(direct, s, power), yd)])
    ridge, power, *_ = max(control, key=lambda r: r[2])
    log("best appearance", ridge, power, max(a[2] for a in control))
    search = []
    for ratio in [1.0, 0.3, 3.0, 10.0]:
        for name, w, s in g.solve([ridge, ratio]):
            a = t.mm(x[:, : len(w)], scale(w, s, power).half(), out_dtype=t.float32)
            if name == "appearance":
                base = a
            else:
                for alpha in [1.0, 0.75, 1.25, 0.5, 1.5, 0.25, 0.0]:
                    search.append(
                        [name, ratio, alpha, *hits(base + alpha * (a - base), yd)]
                    )
        log("penalty ratio", ratio, max(search[-14:], key=lambda u: u[3]))
    best = max(search, key=lambda r: r[3])
    cfg = dict(
        penalty=[ridge, best[1]],
        power=power,
        target=best[0],
        alpha=best[2],
        transfer=min(0.35, 0.30 * best[2]),
    )
    pack = build_model(g, cfg)
    scores = {}
    for name, w, s in g.solve(cfg["penalty"]):
        scores[name] = t.mm(
            xd[:, : len(w)], scale(w, s, power).half(), out_dtype=t.float32
        )
    scores["selected"] = scores["appearance"] + cfg["alpha"] * t.mm(
        xd, unpack(pack).half(), out_dtype=t.float32
    )
    devresults = {n: hits(z[dev], yd) for n, z in scores.items()}
    prior = json.load(open("decisions.json"))["development"]["selected"][0]
    # Compare compact classifiers on the exact same training images.
    cfg["advance"] = devresults["selected"][0] > max(prior, devresults["appearance"][0])
    Path("reduced_decision.json").write_text(
        json.dumps(
            dict(choice=cfg, control=control, search=search, development=devresults),
            indent=2,
        )
    )
    log("locked", cfg, devresults)
    results = {n: hits(z[~dev], y[~dev]) for n, z in scores.items()}
    log("second check", results)
    np.savez_compressed(
        "reduced_check.npz",
        truth=y[~dev].cpu().numpy().astype(np.int16),
        **{
            n: z[~dev].topk(5, 1).indices.cpu().numpy().astype(np.int16)
            for n, z in scores.items()
        },
    )
    return cfg


def main():
    f.blocks = [15872, 15872, 16384, 16384, 16384]
    f.widths = [31744, 16384, 16384, 16384]
    f.cuts = [2, 3, 5]
    f.tags = ["appearance", "local", "directional"]
    f.total = sum(f.widths)
    g = Reduced()
    snap = t.load("stats.pt", mmap=True, weights_only=True, map_location="cpu")
    keep = [0, 1, 3, 4, 5]
    g.g = {
        (i, j): snap["g"][k, l].cuda()
        for i, k in enumerate(keep)
        for j, l in enumerate(keep[: i + 1])
    }
    g.s = subset(snap["s"].T.cuda()).T.contiguous()
    g.count = snap["n"].cuda()
    mu = subset(snap["mu"].cuda())
    y = snap["labels"].cuda()
    h = t.from_file(
        "layout_hold.i8", shared=True, size=len(y) * 97280, dtype=t.int8
    ).view(len(y), 97280)
    log("reduced ready")
    cfg = select(g, h, y, mu)
    if cfg["advance"]:
        for a, b in zip(h.split(2048), y.split(2048)):
            g.add(center(subset(a.cuda()), mu), b)
        assert g.count.sum() == 1281167
        params = build_model(g, cfg)
        params.update(mu=mu, transfer=cfg["transfer"], widths=f.widths)
        t.save(params, "reduced_tmp.pt")
        Path("reduced_tmp.pt").replace("reduced.pt")
    log("complete")


if __name__ == "__main__":
    main()
