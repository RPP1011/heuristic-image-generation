"""Evaluation-only upper bounds on what changing the low-band weights could do."""

import json
from itertools import permutations

import numpy as np

from consensus.data import ROOT as PRIOR
from consensus.generate import vocabulary
from consensus.sites import surface, unpack
from discovery.hidden import interval

from .score import write


def limits(hits, weights):
    heights = hits.mean(1)
    actual = float(weights @ heights)
    best = max(float(np.array(order) @ heights) for order in permutations(weights))
    n = hits.sum(0)
    individual = np.r_[0, np.cumsum(np.sort(weights)[::-1])][n].mean()
    return [
        actual,
        float(heights.mean()),
        best,
        float(individual),
        float((n == 0).mean()),
    ]


def report():
    meta = json.loads((PRIOR / "base-sources.json").read_bytes())
    baseline = json.loads((PRIOR / "evaluation.json").read_bytes())
    bank = vocabulary()
    table = {}
    with np.load(PRIOR / "sites.npz") as f:
        for word, poses in meta.items():
            data = table[word] = []
            for k, (pose, row) in enumerate(
                zip(poses, baseline[word]["isolated"], strict=True)
            ):
                hits, known = unpack(f, "isolated", word, k, surface(bank, word, k))
                values = limits(hits, np.array(pose["band_means"][0]))
                np.testing.assert_allclose(
                    np.array(values)[[0, 1, 4]], np.array(row["values"])[[8, 0, 12]]
                )
                data.append(
                    {"known": sum(known), "singles": row["singles"], "bounds": values}
                )
    result = {
        "fields": ["actual", "equal", "best_order", "best_by_site", "unsupported"],
        "observations": table,
    }
    for name, complete in [("all", False), ("complete", True)]:
        records = {}
        singles = []
        n = 0
        for w, rows in table.items():
            eligible = [r for r in rows if not complete or r["known"] == 3]
            n += len(eligible)
            if eligible:
                records[w] = np.mean([t["bounds"] for t in eligible], 0)
            singles.extend([r["bounds"] for r in eligible for _ in range(r["singles"])])
        x = np.stack(list(records.values()))
        result[name] = {
            "words": len(records),
            "poses": n,
            "means": interval(x),
            "delta": interval(x[:, 1:4] - x[:, [0]]),
            "singles": len(singles),
            "at_most_half": (np.array(singles)[:, :4] <= 0.5).sum(0).tolist(),
        }
    return result


if __name__ == "__main__":
    values = report()
    write("bounds", values)
    print(values["all"], values["complete"])
