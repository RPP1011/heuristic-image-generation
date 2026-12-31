"""Calibrate on a reserved subset. Score each source of evidence separately and together."""

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from continuum.grid import features, leaves
from planning import grammar, intent, roles
from planning.data import ROOT, pyramid, train_masks, trees

SOURCES = ["local", "grammar", "roles", "intent"]


def load():
    return {name: dict(np.load(f"run/plan_{name}.npz")) for name in SOURCES[1:]}


def collect(src, keep, n, weights, tree, draws):
    layers = pyramid(src["colors"][keep].astype("f"))
    b = keep.sum()
    known = {k: src[str(k)][keep].astype(np.int16) for k in [4, 8, 16] if k <= n}
    doc = intent.plan(weights["intent"], src["texts"][keep].tolist())
    rng = np.random.default_rng(71 + n)
    picks = np.array([rng.choice(n * n, draws, replace=False) for _ in range(b)])
    out = []
    for pos in picks.T:
        y, x = divmod(pos, n)
        z = features(layers[n], layers[2 * n], y, x)
        base = np.log(tree["p"][leaves(tree, z)])
        g, _ = grammar.vote(weights["grammar"], n, known, y, x)
        r, _ = roles.vote(weights["roles"], n, known, y, x)
        t = intent.vote(weights["intent"], n, doc, y, x)
        out.append((np.stack([base, g, r, t], axis=2), known[n][np.arange(b), y, x]))
    return np.vstack([x for x, _ in out]), np.concatenate([y for _, y in out]), picks


def calibrated(x, y, mask):
    actual = x[np.arange(len(x)), y].mean(0, dtype=float)

    def loss(a):
        z = np.einsum("bki,i->bk", x, a)
        denom = logsumexp(z, axis=1)
        expected = np.einsum("bk,bki->i", np.exp(z - denom[:, None]), x) / len(y)
        return denom.mean() - actual @ a, expected - actual

    res = minimize(
        loss,
        np.array([1.0, 0.0, 0.0, 0.0]),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0, 3) if v else (0, 0) for v in mask],
        tol=1e-9,
    )
    if not res.success:
        raise ValueError(res.message)
    return res.x


def scores(x, y, coef, batch):
    z = np.einsum("bki,i->bk", x, coef)
    bits = (logsumexp(z, axis=1) - z[np.arange(len(y)), y]) / np.log(2)
    return bits.reshape(-1, batch).mean(0)


def interval(a):
    rng = np.random.default_rng(3105)
    draws = a[rng.integers(0, len(a), (2000, len(a)))].mean(1)
    return [float(a.mean()), *np.quantile(draws, [0.025, 0.975]).tolist()]


def evaluate():
    src = np.load(ROOT / "evidence.npz")
    ids = src["ids"]
    train, val, test = train_masks(ids)
    w = load()
    base = trees()
    result = {
        "fit": int(train.sum()),
        "calibration": int(val.sum()),
        "test": int(test.sum()),
        "columns": SOURCES,
        "levels": {},
    }
    per = {"ids": ids[test]}
    for n in [8, 16]:
        x, y, _ = collect(src, val, n, w, base[n], 8)
        coefs = {"original": np.array([1, 0, 0, 0])}
        for key, mask in {
            "local": [1, 0, 0, 0],
            "all": [1] * 4,
            "no_grammar": [1, 0, 1, 1],
            "no_roles": [1, 1, 0, 1],
            "no_intent": [1, 1, 1, 0],
        }.items():
            coefs[key] = calibrated(x, y, mask)
        x, y, pos = collect(src, test, n, w, base[n], 24)
        b = int(test.sum())
        bits = {k: scores(x, y, v, b) for k, v in coefs.items()}
        # Re-evaluate cross-photo prompts at the actual sampled positions.
        shuffled = np.roll(src["texts"][test], 1)
        doc = intent.plan(w["intent"], shuffled.tolist())
        for i, p in enumerate(pos.T):
            x[i * b : (i + 1) * b, :, 3] = intent.vote(
                w["intent"], n, doc, *divmod(p, n)
            )
        bits["shuffled_text"] = scores(x, y, coefs["all"], b)
        result["levels"][str(n)] = {
            "weights": {k: v.tolist() for k, v in coefs.items()},
            "bits": {k: float(v.mean()) for k, v in bits.items()},
            "gain_vs_control": {
                k: interval(v - bits["all"]) for k, v in bits.items() if k != "all"
            },
        }
        per[f"positions_{n}"] = pos.astype("u1")
        for key, values in bits.items():
            per[f"{key}_{n}"] = values.astype("f")
        print(n, result["levels"][str(n)], flush=True)
    costs = {
        name: Path("run/plan_" + name + ".npz").stat().st_size for name in SOURCES[1:]
    }
    result["bytes"] = costs
    result["calibration_per_image"] = 8
    result["test_per_image"] = 24
    result["estimated_bits_saved_per_grid"] = sum(
        n * n * result["levels"][str(n)]["gain_vs_control"]["local"][0] for n in [8, 16]
    )
    np.savez_compressed("run/plan_scores.npz", **per)
    Path("run/plan_eval.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    evaluate()
