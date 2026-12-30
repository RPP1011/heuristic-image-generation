"""Classifiers for matched neighborhood ablations. Training split only."""

from pathlib import Path
import time, json, gc
import numpy as np
import torch as t
import fit_layout as f
from fit_layout import quantize, unpack, hits, scale, log
from motifs import D, load, representations, fisher, root
from source import order
from reduced import Reduced

BASE = [31744, 16384, 16384, 16384]
BLOCK = [15872, 15872, 16384, 16384, 16384]
OUT = Path("proxy")
OUT.mkdir(exist_ok=True)


def configure(key):
    base = key == "pair"
    f.blocks = BLOCK if base else [D // 4] * 4
    f.widths = BASE if base else [D]
    f.total = sum(f.widths)
    f.tags = ["appearance", "directional"] if base else [key]
    f.cuts = [2, 5] if base else [4]
    f.out = root

    def reader(i):
        return np.load(root / f"{i}{key}.npy"), np.load(root / f"{i}y.npy")

    f.read = reader


def score(x, w):
    return t.mm(x[:, : len(w)], w.half(), out_dtype=t.float32)


def pair_fit(g, x):
    # Follow the fixed settings of the previous best compact model.
    delta = t.zeros(f.total, 1000, device="cuda")
    for name, w, s in g.solve([0.16, 0.3]):
        norm = scale(w, s, 1.3)
        delta[: len(w)].add_(norm, alpha=1 if name == "directional" else -1)
        if name == "appearance":
            first = score(x, norm)
    return first + 0.5 * score(x, unpack(quantize(delta)))


def perturb(mu, weight):
    model = load("motifs")
    z = []
    for i in order:
        cells = t.as_tensor(np.load(root / f"{i}cells.npy"), device="cuda")
        _, perm = representations(cells, model, True)
        z.append(score(f.center(fisher(perm, model["motif"]), mu), weight))
    return t.cat(z)


def branch(key):
    configure(key)
    s = np.zeros(f.total, dtype=np.float64)
    for i in order:
        s += np.load(root / f"{i}{key}_sum.npy")
    mu = t.as_tensor(s / 1241487, device="cuda", dtype=t.float32)
    g = Reduced() if key == "pair" else f.Gram()
    log("begin", key)
    hold, y = f.build(g, order, mu)
    assert int(g.count.sum()) == 1241487 and g.count.min() > 0
    x = t.cat([f.center(a.cuda(), mu) for a in hold.split(1024)])
    dev = t.arange(len(y), device="cuda") % 128 < 80
    if key == "pair":
        out = pair_fit(g, x)
        t.save(dict(raw=out.cpu(), labels=y.cpu()), OUT / "pair.pt")
        log("compact development", hits(out[dev], y[dev]))
        return
    trials = []
    for penalty in [0.05, 0.16, 0.48, 1.4]:
        for _, w, sig in g.solve(penalty):
            raw = score(x[dev], w)
            for power in [1.0, 1.3, 1.6]:
                h = hits(scale(raw, sig, power), y[dev])
                trials.append([penalty, power, *h])
        log(key, penalty, trials[-2])
    penalty, power, *_ = max(trials, key=lambda u: u[2])
    for _, w, sig in g.solve(penalty):
        state = quantize(scale(w, sig, power))
    weight = unpack(state)
    z = score(x, weight)
    obj = dict(raw=z.cpu(), labels=y.cpu(), trials=trials, penalty=penalty, power=power)
    if key == "motif":
        obj["permuted"] = perturb(mu, weight).cpu()
    t.save(obj, OUT / f"{key}.pt")
    log("development", key, hits(z[dev], y[dev]))
    del weight, state, x
    if key == "motif":
        for a, b in zip(hold.split(2048), y.split(2048)):
            g.add(f.center(a.cuda(), mu), b)
        assert int(g.count.sum()) == 1281167
        for _, w, sig in g.solve(penalty):
            params = quantize(scale(w, sig, power))
        params.update(mu=mu)
        t.save(params, "motif_weights.partial")
        Path("motif_weights.partial").replace("motif_weights.pt")
        log("refit complete", int(g.count.sum()))


def select():
    obj = {
        k: t.load(OUT / f"{k}.pt", map_location="cuda", weights_only=True)
        for k in ["pair", "bag", "motif"]
    }
    y = obj["pair"]["labels"]
    assert all(t.equal(y, o["labels"]) for o in obj.values())
    dev = t.arange(len(y), device="cuda") % 128 < 80
    base = obj["pair"]["raw"]
    trials = {}
    pred = {"pair": base}
    for name in ["bag", "motif"]:
        pred[name] = o = obj[name]["raw"]
        trials[name] = [
            [a, *hits((base + a * o)[dev], y[dev])]
            for a in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0, 1.25, 1.5, 2.0]
        ]
        alpha = max(trials[name], key=lambda r: r[1])[0]
        pred["pair_" + name] = base + alpha * o
    model = {
        name: {k: obj[name][k] for k in ["penalty", "power", "trials"]}
        for name in ["bag", "motif"]
    }
    alpha = max(trials["motif"], key=lambda r: r[1])[0]
    # Only the ordered arm is a candidate for the full classifier. Use conservative
    # scaling because the earlier classifier already sees detailed image structure.
    beta = min(0.25, 0.24 * alpha)
    pred["equal_weight_bag"] = base + alpha * pred["bag"]
    choice = dict(
        models=model,
        blends=trials,
        alpha=alpha,
        transfer=beta,
        development={k: hits(a[dev], y[dev]) for k, a in pred.items()},
    )
    Path("motif_choice.json").write_text(json.dumps(choice, indent=2))
    log("locked", alpha, beta, choice["development"])
    pred = {k: a[~dev] for k, a in pred.items()}
    y = y[~dev]
    pred["permuted"] = obj["motif"]["permuted"]
    pred["pair_permuted"] = pred["pair"] + alpha * pred["permuted"]
    confirm = {k: hits(a, y) for k, a in pred.items()}
    np.savez_compressed(
        "motif_confirmation.npz",
        truth=y.cpu().numpy().astype(np.int16),
        **{
            k: s.topk(5, 1).indices.cpu().numpy().astype(np.int16)
            for k, s in pred.items()
        },
    )
    log("confirmation", confirm)
    Path("motif_check.json").write_text(json.dumps(confirm, indent=2))
    log("complete")


if __name__ == "__main__":
    while not all((root / f"{i}.ok").exists() for i in order):
        time.sleep(4)
    for key in ["pair", "bag", "motif"]:
        if (OUT / f"{key}.pt").exists() and (
            key != "motif" or Path("motif_weights.pt").exists()
        ):
            continue
        branch(key)
        gc.collect()
        t.cuda.empty_cache()
    select()
