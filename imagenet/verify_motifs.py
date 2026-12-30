"""NumPy-only audit of multiscale neighborhood scores and paired changes."""

import json
from pathlib import Path
import numpy as np


def flags(y, p):
    assert p.shape == (len(y), 5) and p.min() >= 0 and p.max() < 1000
    assert (np.diff(np.sort(p, axis=1), axis=1) > 0).all()
    h = p == y[:, None]
    return h[:, 0], h.any(1)


def paired(old, new):
    plus = int((new & ~old).sum())
    minus = int((old & ~new).sum())
    n = len(old)
    diff = (plus - minus) / n
    hw = 1.96 * (((plus + minus) / n - diff**2) / n) ** 0.5
    return dict(
        gains=plus,
        losses=minus,
        points=round(diff * 100, 5),
        interval=[round(100 * (diff - hw), 4), round(100 * (diff + hw), 4)],
    )


def compare(data, tests):
    y = data["truth"]
    assert len(np.unique(y)) == 1000
    by = {k: flags(y, p) for k, p in data.items() if k != "truth"}
    z = {"n": len(y), "counts": {k: [int(u.sum()) for u in v] for k, v in by.items()}}
    for a, b in tests:
        z[a + "_to_" + b] = [paired(u, v) for u, v in zip(by[a], by[b])]
    return z


def run():
    sub = dict(np.load("motif_confirmation.npz"))
    assert len(sub["truth"]) == 14880
    original = np.load("reduced_check.npz")
    assert np.array_equal(sub["truth"], original["truth"])
    sub["previous"] = original["selected"]
    check = compare(
        sub,
        [
            ("pair", "pair_motif"),
            ("pair", "pair_bag"),
            ("pair_bag", "pair_motif"),
            ("bag", "motif"),
            ("equal_weight_bag", "pair_motif"),
            ("pair_permuted", "pair_motif"),
            ("permuted", "motif"),
        ],
    )
    assert all(
        check["counts"][k] == v for k, v in json.load(open("motif_check.json")).items()
    )
    check["changed_control_top1"] = int(
        (sub["previous"][:, 0] != sub["pair"][:, 0]).sum()
    )
    result = {"confirmation": check}
    path = Path("motif_validation.npz")
    if path.exists():
        raw = dict(np.load(path))
        ref = np.load("reduced_eval.npz")
        y = raw["truth"]
        assert (
            len(y) == 50000
            and (np.bincount(y) == 50).all()
            and np.array_equal(y, ref["truth"])
        )
        raw["archived"] = ref["reduced"]
        result["validation"] = v = compare(
            raw, [("baseline", "arrangements"), ("archived", "arrangements")]
        )
        assert v["counts"]["archived"] == [33183, 41784]
        v["changed_baseline_top1"] = int(
            (raw["baseline"][:, 0] != raw["archived"][:, 0]).sum()
        )
        v["changed_baseline_top5"] = int(
            (raw["baseline"] != raw["archived"]).any(1).sum()
        )
        h, q = (raw[k][:, 0] == y for k in ["baseline", "arrangements"])
        changes = np.bincount(y[q], minlength=1000) - np.bincount(y[h], minlength=1000)
        v["improved_tied_declined"] = [
            int((changes > 0).sum()),
            int((changes == 0).sum()),
            int((changes < 0).sum()),
        ]
    Path("motif_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    for name, p in result.items():
        print(name, p["counts"])
    return result


if __name__ == "__main__":
    run()
