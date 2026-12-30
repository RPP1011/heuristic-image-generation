"""Pool loss across scales and seeds before taking roots. Pair by validation photo."""

import json

import numpy as np

from predict import ARMS, RUN, SEEDS, library


def shapes(b):
    s = int(np.sqrt(b.shape[1]))
    y, x = np.mgrid[:s, :s]
    axes = np.stack([a.ravel() - a.mean() for a in (x, y)]) / x.std()
    plane = ((b @ axes.T / (s * s)) ** 2).sum(1)
    a = b.reshape(-1, s, s)
    roughness = (
        np.diff(a, axis=1) ** 2 + np.diff(a, axis=2).transpose(0, 2, 1) ** 2
    ).mean((1, 2)) / 2
    return plane, roughness


def structure():
    out = {}
    for arm in ARMS:
        values = []
        for seed in SEEDS:
            levels = library(arm, seed)
            records = []
            for j, b in enumerate(levels[1:], 1):
                plane, roughness = shapes(b)
                ids = np.load(RUN / f"predict_{seed}.npz")[f"{arm}_{j}"][:, :, 0]
                copies = (ids == ids[:, 0:1]).all(1)
                usage = np.load(RUN / f"predict_use_{seed}.npz")[f"{arm}_{j}"][0]
                records.append(
                    [
                        plane.mean(),
                        (plane >= 0.8).sum(),
                        copies.sum(),
                        roughness.mean(),
                        np.average(plane, weights=usage),
                    ]
                )
            values.append(records)
        out[arm] = np.mean(values, 0).tolist()
    return out


def data():
    scores = {}
    for seed in SEEDS:
        for k, x in np.load(RUN / f"predict_scores_{seed}.npz").items():
            scores.setdefault(k, []).append(x.astype(float))
    linear = np.load(RUN / "predict_linear.npz")["linear"]
    scores["linear"] = [linear.reshape(len(linear), 12).astype(float)]
    return scores


def summary():
    scores = data()
    result = {}
    rng = np.random.default_rng(413)
    n = len(scores["recon"][0])
    draws = rng.integers(0, n, (2000, n))
    paired = {}
    for k, models in scores.items():
        a = np.stack(models, axis=0)
        x = a[:, :, :12].reshape(len(a), n, 3, 4)
        pooled = x.mean((0, 2))
        v = {
            "rmse": np.sqrt(pooled.mean(0)).tolist(),
            "size": np.sqrt(x.mean((0, 1))).tolist(),
            "seeds": np.sqrt(x.mean((1, 2))).tolist(),
        }
        if a.shape[2] > 12:
            v["psnr"] = float(10 * np.log10(255**2 / a[:, :, 12].mean()))
            v["bits"] = float(a[:, :, 13].mean())
        result[k] = v
        if k in ["recon", "joint"]:
            paired[k] = np.stack(
                [np.sqrt(col[draws].mean(1)) for col in pooled.T], axis=1
            )
    ci = np.percentile(paired["joint"] - paired["recon"], [2.5, 97.5], axis=0)
    return {"scores": result, "shape": structure(), "joint_minus_recon_95": ci.tolist()}


if __name__ == "__main__":
    result = summary()
    for k, v in result["scores"].items():
        print(k, np.round(v["rmse"], 4), v.get("psnr"))
        print(np.round(v["size"], 3))
        if k in ARMS:
            print(np.round(result["shape"][k], 4))
    print(result["joint_minus_recon_95"])
    (RUN / "predict.json").write_text(json.dumps(result, indent=2) + "\n")
