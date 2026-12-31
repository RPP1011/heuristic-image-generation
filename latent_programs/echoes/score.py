"""Score sealed forecasts on all sites, with paired resampling of photographs."""

import json

import numpy as np

from assemblies.relations import dictionary
from discovery.freeze import digest
from discovery.hidden import interval

from .data import METHODS, ROOT
from .forecast import SOURCES
from .ring import CORE, cells


def labels(x):
    gray = x.mean(-1)
    motif = ((gray - gray.mean(-1, keepdims=True)) @ dictionary().T).argmax(-1)
    v = gray.reshape(*gray.shape[:-1], 2, 2, 2, 2).var((-3, -1))
    return motif, v.reshape(*gray.shape[:-1], 4).argmax(-1), gray.std(-1)


def metrics(key, path):
    with np.load(ROOT / (key + ".npz")) as f, np.load(path) as source:
        assert f["methods"].tolist() == METHODS and str(f["source"]) == digest(path)
        assert np.array_equal(f["ids"], source["ids"].astype(str))
        observed = np.stack(
            [
                cells(x[..., :3], p.astype(int), CORE)
                for x, p in zip(source["grids"], f["points"], strict=True)
            ]
        ).astype(float)
        forecasts = f["values"].astype(float) / 256
    typ, pos, std = labels(observed)
    values = []
    for estimate in forecasts.transpose(1, 0, 2, 3, 4):
        t, p, _ = labels(estimate)
        values.append(
            np.stack(
                [
                    np.square(estimate - observed).mean((-1, -2)),
                    t == typ,
                    p == pos,
                    (t == typ) & (p == pos),
                ],
                -1,
            )
        )
    v = np.stack(values, 2)
    result = {}
    for k, valid in (("all", np.ones_like(std, bool)), ("high", std >= 2)):
        count = valid.sum(1)
        means = (valid[..., None, None] * v).sum(1) / np.maximum(
            count[:, None, None], 1
        )
        a = means[count > 0]
        diffs = (a[:, 3:] - a[:, :3]) * np.array([-1, 1, 1, 1])
        result[k] = {
            "positions": int(valid.sum()),
            "photos": len(a),
            "methods": interval(a),
            "gain": interval(diffs),
        }
        print(key, k, len(a), np.round(a.mean(0), 4), flush=True)
    return result


if __name__ == "__main__":
    record = {
        "columns": ["mse", "motif", "quadrant", "both"],
        "methods": METHODS,
        "gain": "ordered against each preceding method, positive favors ordered",
    }
    for name, path in SOURCES.items():
        record[name] = metrics(name, path)
    (ROOT / "scores.json").write_text(json.dumps(record, indent=1) + "\n")
