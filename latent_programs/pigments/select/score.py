"""Score anchor transfer, including ordered trials with closer competing points."""

import json
from collections import defaultdict

import numpy as np

from discovery.hidden import interval
from pigments.data import PANELS
from pigments.data import ROOT as PRIOR

from .generate import METHODS, ROOT, field, profile


def characterize(ids, terms, xy, rgb, vote):
    lab, mass = profile(rgb.astype("f") / 255, vote)
    lab = lab.reshape(-1, 4, 3)
    mass = mass.reshape(-1, 4, mass.shape[-1])

    def evaluate(j):
        return field(lab[:, [j]], lab[:, 1:3], mass[:, [j]], mass[:, 1:3])

    a = evaluate(0)
    b = evaluate(3)
    edits = np.concatenate(
        [a, (b[..., 2] * b[..., 3])[..., None], (a[..., 2] * a[..., 3])[..., None]],
        axis=-1,
    )
    pid = ((xy[:, 1:3] - xy[:, [0]]) ** 2).sum(2)
    keep = (pid.min(1) > 16) & (xy[:, 1] != xy[:, 2]).any(1)
    closer = pid[:, 1] <= pid[:, 0]
    return [
        [k, t.tolist(), bool(ok), bool(c), v.tolist()]
        for k, t, ok, c, v in zip(ids, terms, keep, closer, edits, strict=True)
    ]


def summary(rows, hard):
    by = defaultdict(list)
    n = 0
    for uid, _, ok, near, d in rows:
        if not ok or (hard and not near):
            continue
        pos, neg = np.array(d)
        diff = pos - neg
        by[uid].append(
            np.stack([pos, neg, diff, 0.5 + 0.5 * np.sign(diff), diff == 0], 1)
        )
        n += 1
    x = np.stack([np.mean(items, axis=0) for items in by.values()])
    delta = x[:, [-1], 2] - x[:, :-1, 2]
    table = interval(x)
    limits = interval(delta)
    return {
        "photos": len(by),
        "ordered": n,
        "measures": ["positive", "negative", "difference", "rank", "tie"],
        "methods": dict(zip(METHODS, table, strict=True)),
        "difference_advantage": dict(zip(METHODS[:-1], limits, strict=True)),
        "passed": bool(
            table[-1][2][1] > 0
            if hard
            else table[-1][0][0] >= 0.4 and all(v[1] > 0 for v in limits)
        ),
    }


def score(s):
    with np.load(PRIOR / "lookup.npz") as ref, np.load(ROOT / (s + ".npz")) as f:
        rows = characterize(f["ids"], f["terms"], f["xy"], f["rgb"], ref["vote"])
    d = {
        "total": len(rows),
        "excluded": sum(not r[2] for r in rows),
        "all": summary(rows, False),
        "closer": summary(rows, True),
    }
    (ROOT / (s + "-matches.json")).write_text(
        json.dumps(rows, separators=(",", ":")) + "\n"
    )
    (ROOT / (s + "-scores.json")).write_text(json.dumps(d, indent=1) + "\n")
    print(
        s,
        d["excluded"],
        d["all"]["passed"],
        d["closer"]["passed"],
        np.round([v[2][0] for v in d["all"]["methods"].values()], 4),
    )


if __name__ == "__main__":
    for split in PANELS:
        score(split)
