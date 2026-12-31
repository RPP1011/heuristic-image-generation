"""Evaluate complete fields at all source landmarks. Only this step reads annotations."""

import hashlib
import json
import tarfile
from collections import defaultdict

import numpy as np

from discovery.hidden import interval

from .data import ROOT, archive
from .features import SIDE, STEP, N
from .match import METHODS

COLUMNS = ["pck05", "pck10", "pck20", "error"]


def annotations():
    split = json.loads((ROOT / "split.json").read_bytes())
    table = {}
    with tarfile.open(archive(), "r|gz") as stream:
        for item in stream:
            if not item.isfile():
                continue
            if item.name == "SPair-71k/Layout/large/test.txt":
                layout = stream.extractfile(item).read()
                assert hashlib.sha256(layout).hexdigest() == split["layout"]
            elif item.name.startswith(
                "SPair-71k/PairAnnotation/test/"
            ) and item.name.endswith(".json"):
                table[item.name.split("/")[-1][:-5]] = json.loads(
                    stream.extractfile(item).read()
                )
    names = layout.decode().splitlines()
    assert len(names) == len(split["pairs"]) == 12234
    for name in names:
        yield name, table[name]


def predictions():
    i = 0
    for p in sorted(ROOT.glob("fields-*.npz")):
        assert p.stem == f"fields-{i:05}"
        with np.load(p) as f:
            assert f["methods"].tolist() == METHODS
            values = f["delta"].astype("f") / f["scale"].item()
        assert values.shape[1:] == (len(METHODS), N, N, 2)
        yield from values
        i += len(values)
    assert i == 12234


def at(field, source):
    # Bilinear interpolation of displacement with nearest boundary extension.
    x, y = np.clip(source * SIDE / STEP - 0.5, 0, N - 1).T
    i, j = x.astype(int), y.astype(int)
    dx, dy = (x - i)[:, None], (y - j)[:, None]
    ii, jj = np.minimum(i + 1, N - 1), np.minimum(j + 1, N - 1)
    first = (1 - dx) * field[:, j, i] + dx * field[:, j, ii]
    second = (1 - dx) * field[:, jj, i] + dx * field[:, jj, ii]
    return source + ((1 - dy) * first + dy * second) / SIDE


def errors(row, field):
    u, v = [np.asarray(row[k + "_kps"], float) for k in ("src", "trg")]
    assert u.shape == v.shape and u.shape[1] == 2 and len(u) > 0
    src, dst = [np.array(row[k + "_imsize"][:2]) for k in ("src", "trg")]
    bounds = np.array(row["trg_bndbox"])
    span = max(bounds[2:] - bounds[:2])
    assert span > 0
    locations = at(field, (u + 0.5) / src) * dst - 0.5
    return np.linalg.norm(locations - v, axis=2) / span


def records():
    names = []
    values = []
    for (name, row), f in zip(annotations(), predictions(), strict=True):
        names.append(name)
        values.append(errors(row, f))
    return names, values


def result(names, counts, e):
    keys = defaultdict(list)
    assert len(names) == len(counts) and e.shape == (len(METHODS), sum(counts))
    assert np.isfinite(e).all() and min(counts) > 0
    data = np.stack([e <= 0.05, e <= 0.1, e <= 0.2, e], axis=-1)
    values = (
        np.add.reduceat(data, np.r_[0, np.cumsum(counts)[:-1]], axis=1).transpose(
            1, 0, 2
        )
        / counts[:, None, None]
    )
    for i, k in enumerate(names):
        keys[k.split(":")[-1]].append(i)
    categories = {
        k: {
            "pairs": len(g),
            "landmarks": int(counts[g].sum()),
            "mean": values[g].mean(0).tolist(),
        }
        for k, g in sorted(keys.items())
    }
    x = np.stack([t["mean"] for t in categories.values()])
    delta = interval(x[:, [-1]] - x)
    pass_test = [v[1][1] > 0 for v in delta]
    return {
        "methods": METHODS,
        "columns": COLUMNS,
        "pairs": len(names),
        "landmarks": int(sum(counts)),
        "categories": categories,
        "paired_delta": delta,
        "mean": interval(x),
        "pair_weighted": values.mean(0).tolist(),
        "transfer": all(pass_test[i] for i in (0, 1, 4)),
        "consensus": pass_test[2],
        "learned_weights": pass_test[3],
    }


def run():
    names, values = records()
    counts = np.asarray([x.shape[1] for x in values])
    e = np.concatenate(values, axis=1)
    out = result(names, counts, e)
    np.savez_compressed(ROOT / "distances.npz", names=names, counts=counts, distance=e)
    (ROOT / "landmarks.json").write_text(json.dumps(out, indent=1) + "\n")
    print(out["pairs"], out["landmarks"], len(out["categories"]))
    print(np.array(out["mean"])[:, :, 0].round(4))
    print(np.array(out["paired_delta"])[:, 1].round(5))
    print(out["transfer"], out["consensus"], out["learned_weights"])


if __name__ == "__main__":
    run()
