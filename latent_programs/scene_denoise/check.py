"""Conditional Gaussian denoising of one masked path. No training updates."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import softmax

from partfirst.completion import (
    Bank,
    frame,
    hide_index,
    paths,
    proximity,
    query,
    survivors,
    truth,
)

OUT = Path("run/scene_denoise")
NAMES = ["top", "mean", "expected", "draw", "denoise"]
SIGMAS = np.geomspace(1024.0, 8.0, 8)
SEEDS = 8


def sample_paths(candidates, rng):
    rows = sorted(candidates.values(), key=lambda v: -v[0])
    paths_ = np.stack([row[1] for row in rows])
    log_weight = np.asarray([row[0] for row in rows]) / 0.06
    # Canonical direction, independent of the missing stroke.
    flip = np.sum((paths_[:, ::-1] - paths_[0]) ** 2, axis=(1, 2)) < np.sum(
        (paths_ - paths_[0]) ** 2, axis=(1, 2)
    )
    paths_[flip] = paths_[flip, ::-1]
    prob = softmax(log_weight)
    flat = paths_.reshape(len(rows), -1)
    center = prob @ flat
    utility = np.eye(len(rows))
    for i, a in enumerate(paths_):
        for j, b in enumerate(paths_[:i]):
            utility[i, j] = utility[j, i] = proximity(a, b)
    best = np.argmax(utility @ prob)
    # Deterministic variance-exploding reverse steps using the analytic
    # Gaussian mixture denoiser, with independent random initial conditions.
    x = center + SIGMAS[0] * rng.standard_normal((SEEDS, len(center)))
    for sigma, lower in zip(SIGMAS, [*SIGMAS[1:], 0.0]):
        logits = log_weight - cdist(x, flat, "sqeuclidean") / (2 * sigma**2)
        pred = softmax(logits, axis=1) @ flat
        x = pred + (x - pred) * (lower / sigma)
    return [
        paths_[:1],
        center.reshape(1, 48, 2),
        paths_[best : best + 1],
        paths_[rng.choice(len(rows), size=SEEDS, p=prob)],
        x.reshape(SEEDS, 48, 2),
    ]


def main():
    data = Path("cache/partfirst")
    src = Path("run/partfirst")
    train, test = [json.loads((data / f"{s}.json").read_bytes()) for s in ("train", "test")]
    programs = json.loads((src / "strokes.json").read_bytes())
    names = json.loads((src / "sources.json").read_bytes())["fresh"]
    baseline = json.loads((src / "completion.json").read_bytes())
    detail = {}
    for i, name in enumerate(names):
        pool = [[np.asarray(line, float).T for line in drawing] for drawing in train[name]]
        bank = Bank(paths(programs[name]), training=pool)
        scores = []
        for row, drawing in enumerate(test[name]):
            if len(drawing) < 2:
                continue
            index = hide_index("test", name, row, len(drawing))
            visible = survivors(drawing, index)
            if frame(visible) is None:
                continue
            props = bank.proposals(query(visible))
            rng = np.random.default_rng([2024, i, row])
            estimates = sample_paths(props, rng)
            target = truth(visible, drawing[index])
            scores.append(
                [row, index, *[float(np.mean([proximity(v, target) for v in group])) for group in estimates]]
            )
        prior = baseline["fresh"]["per_noun"][name]["rows"]
        np.testing.assert_array_equal(np.array(scores)[:, :2], np.array(prior)[:, :2])
        np.testing.assert_allclose(np.array(scores)[:, 2], np.array(prior)[:, -2], atol=5.1e-7)
        detail[name] = scores
    a = np.stack([np.mean(np.array(rows)[:, 2:], axis=0) for rows in detail.values()])
    assert len(a) == 52 and sum(map(len, detail.values())) == 2226
    rng = np.random.default_rng(81723)
    ids = rng.integers(0, len(a), size=(10000, len(a)))
    pairs = {}
    for j, method in enumerate(NAMES[:-1]):
        delta = a[:, -1] - a[:, j]
        pairs[method] = {
            "mean": float(delta.mean()),
            "ci95": np.quantile(delta[ids].mean(1), [0.025, 0.975]).tolist(),
            "improved": int((delta > 1e-8).sum()),
            "range": [float(delta.min()), float(delta.max())],
        }
    result = {
        "eligible": sum(map(len, detail.values())),
        "nouns": len(a),
        "means": dict(zip(NAMES, a.mean(0).tolist())),
        "denoise_minus": pairs,
    }
    print(json.dumps(result, indent=2), flush=True)
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    (OUT / "scores.json").write_text(
        json.dumps({"columns": ["row", "hidden", *NAMES], "scores": detail}, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    main()
