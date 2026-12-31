"""Evaluate complete fields at all source landmarks. Only this step reads annotations."""

import hashlib
import json
import tarfile
from collections import defaultdict

import numpy as np

from discovery.hidden import interval
from transport.data import archive
from transport.features import N
from transport.score import errors

from .data import ROOT
from .match import METHODS

COLUMNS = ["pck05", "pck10", "pck20", "error"]


def annotations():
    split = json.loads((ROOT / "split.json").read_bytes())
    table = {}
    with tarfile.open(archive(), "r|gz") as stream:
        for item in stream:
            if not item.isfile():
                continue
            if item.name == "SPair-71k/Layout/large/val.txt":
                layout = stream.extractfile(item).read()
                assert hashlib.sha256(layout).hexdigest() == split["layout"]
            elif item.name.startswith(
                "SPair-71k/PairAnnotation/val/"
            ) and item.name.endswith(".json"):
                table[item.name.split("/")[-1][:-5]] = json.loads(
                    stream.extractfile(item).read()
                )
    names = layout.decode().splitlines()
    assert len(names) == len(split["pairs"]) == 5384
    for name in names:
        yield name, table[name]


def predictions():
    i = 0
    for p in sorted(ROOT.glob("fields-*.npz")):
        assert p.stem == f"fields-{i:05}"
        with np.load(p) as f:
            assert f["methods"].tolist() == METHODS
            values = f["delta"].astype("f") / f["scale"].item()
        assert values.shape[1:] == (2, len(METHODS), N, N, 2)
        yield from values
        i += len(values)
    assert i == 5384


def result(names, counts, e, methods=METHODS):
    keys = defaultdict(list)
    assert len(names) == len(counts) and e.shape == (len(methods), sum(counts))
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
        "methods": methods,
        "columns": COLUMNS,
        "pairs": len(names),
        "landmarks": int(sum(counts)),
        "categories": categories,
        "paired_delta": delta,
        "mean": interval(x),
        "pair_weighted": values.mean(0).tolist(),
        "transfer": all(pass_test[i] for i in (0, 1, 2)),
        "geometry": pass_test[3] and pass_test[4],
        "orientation": pass_test[5],
    }


def summarize(names, counts, distance, hidden, fresh, flipped):
    index = np.repeat(np.arange(len(counts)), counts)

    def group(keep):
        out = {}
        for task, condition, sites in [
            ("complete", 0, np.ones_like(hidden)),
            ("hidden", 1, hidden),
            ("visible", 1, ~hidden),
        ]:
            mask = sites & keep[index]
            valid = np.bincount(index[mask], minlength=len(counts))
            used = valid > 0
            report = result(names[used], valid[used], distance[condition][:, mask])
            report["empty_pairs"] = int(keep.sum() - used.sum())
            report["empty_categories"] = sorted(
                {n.split(":")[-1] for n in names[keep]} - report["categories"].keys()
            )
            report["reflected"] = int(flipped[used, condition].sum())
            out[task] = report
        return out

    return {"all": group(np.ones_like(fresh)), "disjoint": group(fresh)}


def run():
    names = []
    values = []
    masked = []
    split = json.loads((ROOT / "split.json").read_bytes())
    prior = set(split["overlap"])
    fresh = np.asarray([not prior.intersection(pair) for pair in split["pairs"]])
    for i, ((name, row), fields) in enumerate(
        zip(annotations(), predictions(), strict=True)
    ):
        names.append(name)
        values.append(np.stack([errors(row, f) for f in fields]))
        x = (np.asarray(row["src_kps"])[:, 0] + 0.5) / row["src_imsize"][0]
        masked.append(np.floor(4 * x) == i % 4)
    flags = []
    for p in sorted(ROOT.glob("fields-*.npz")):
        with np.load(p) as data:
            flags.append(data["flipped"])
    doc = {
        "names": np.array(names),
        "counts": np.array([len(x) for x in masked]),
        "distance": np.concatenate(values, axis=2),
        "hidden": np.concatenate(masked),
        "fresh": fresh,
        "flipped": np.concatenate(flags),
    }
    np.savez_compressed(ROOT / "distances.npz", **doc)
    out = summarize(**doc)
    (ROOT / "landmarks.json").write_text(json.dumps(out, indent=1) + "\n")
    for subset, d in out.items():
        for k, r in d.items():
            print(
                subset,
                k,
                r["pairs"],
                r["landmarks"],
                r["reflected"],
                r["transfer"],
                r["geometry"],
                r["orientation"],
            )
            print(np.array(r["mean"])[:, 1, 0].round(5))
            if subset == "all":
                print(np.array(r["paired_delta"])[:, 1].round(5))


if __name__ == "__main__":
    run()
