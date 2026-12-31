"""Source-disjoint motif forecasting. Per-image means are the resampling units."""

import json

import numpy as np

from assemblies.relations import describe, dictionary, fit

from .corpus import CACHE, OUT
from .freeze import digest


def samples(field, seed=174):
    rng = np.random.default_rng(seed)
    xy = np.stack([rng.choice(441, 16, replace=False) for _ in field]).ravel()
    coords = np.column_stack([xy // 21 + 6, xy % 21 + 6])
    ix = np.repeat(np.arange(len(field)), 16)
    bank = dictionary()
    y, part, local, edge = np.vstack(
        [
            describe(field, ix[q], coords[q], bank)
            for q in np.array_split(np.arange(len(ix)), 1 + len(ix) // 2048)
        ]
    ).T
    return {
        "y": y,
        "part": part,
        "local": local,
        "edge": edge,
        "word": np.zeros_like(y),
    }


def teach():
    from concepts.index import photos

    data = photos(False, {})
    ids = json.loads((OUT / "challenge.json").read_text())["train"]
    field = np.stack([data[k][..., :3] for k in ids])
    w = fit(samples(field), 1)
    np.savez_compressed(
        OUT / "neighbors.npz", **{k: w[k] for k in ("base", "part", "local", "edge")}
    )


def per_photo(d, w, key):
    out = []
    for q in np.array_split(np.arange(len(d["y"])), 1 + len(d["y"]) // 2048):
        logits = np.log(w["base"])[None] + w["local"][d["local"][q]]
        if key == "reverse":
            logits += (
                w["part"][d["part"][q]].reshape(-1, 8, 64)[:, ::-1].reshape(-1, 512)
            )
        elif key != "local":
            logits += w[key][d[key][q]]
        p = np.exp(logits)
        p /= p.sum(1, keepdims=True)
        prob = p.reshape(-1, 8, 64)
        y = d["y"][q]
        i = np.arange(len(y))
        out.append(
            -np.log2(
                np.stack([p[i, y], prob.sum(2)[i, y // 64], prob.sum(1)[i, y % 64]], 1)
            )
        )
    return np.vstack(out).reshape(-1, 16, 3).mean(1)


def interval(values, seed=734721):
    rng = np.random.default_rng(seed)
    mean = values.mean(0)
    boots = np.concatenate(
        [
            values[rng.integers(len(values), size=(80, len(values)))].mean(1)
            for _ in range(50)
        ]
    )
    return np.stack(
        [mean, *np.quantile(boots, [0.025, 0.975], axis=0)], axis=-1
    ).tolist()


def evaluate():
    from pathlib import Path

    spec = json.loads((OUT / "challenge.json").read_text())
    report = {}
    fields = {"coco": Path("cache/knowledge/coco39.npz"), "open": CACHE / "open.npz"}
    assert digest(fields["coco"]) == spec["coco"]
    with np.load(OUT / "neighbors.npz") as f:
        w = dict(f)
    for key, path in fields.items():
        with np.load(path) as f:
            ids = f["ids"].astype(str)
            if key == "open":
                assert set(ids) <= set((OUT / "open-ids.txt").read_text().split())
            else:
                assert not set(ids) & set(spec["train"])
            d = samples(f["grids"][..., :3])
        scores = {k: per_photo(d, w, k) for k in ("part", "edge", "local", "reverse")}
        np.savez_compressed(OUT / (key + "-loss.npz"), ids=ids, **scores)
        report[key] = {
            "n": len(ids),
            "sha256": digest(path),
            "columns": ["joint", "offset", "type"],
            "bits": {k: v.mean(0).tolist() for k, v in scores.items()},
            "savings": {
                k: interval(v - scores["part"])
                for k, v in scores.items()
                if k != "part"
            },
        }
    (OUT / "hidden.json").write_text(json.dumps(report, indent=2) + "\n")
    for k, v in report.items():
        print(k, v["n"], np.round(v["savings"]["edge"], 4))


if __name__ == "__main__":
    teach()
    evaluate()
