"""Attribute each occupied site to zero through three known target regions.

These bits come from evaluation labels. Never load them in the generator.
"""

import json
from collections import defaultdict

import numpy as np

from distinctive.attribution import trace_ids
from distinctive.data import CACHE as PRIOR
from knowledge.grounding import masks
from provenance.trace import digest

from .data import CACHE, MODELS, ROOT
from .shape import MODELS as BANKS


def surface(bank, w, k):
    return (bank[w][k][0][..., 7] >= 16).repeat(4, 0).repeat(4, 1)


def measure(word, trace, labels, previous):
    folder = PRIOR if previous else CACHE
    with np.load(folder / "maps" / trace["file"]) as f:
        sites = f["sites"]
        arrays = [f["labels"], f["shares"]] if previous else [f["coeff"]]
        assert digest(sites, *arrays) == trace["hash"]
    hits = np.zeros_like(sites, dtype=bool)
    known = []
    for i, uid in enumerate(trace["source_ids"]):
        m = labels[uid].get(word)
        known.append(m is not None)
        if m is not None:
            hits[i] = np.r_[m.ravel(), False][sites[i]]
    return hits, known


def check(hits, known, inside, values):
    assert hits.shape == (3, inside.sum())
    assert not hits[~np.array(known)].any()
    n = hits.sum(0)
    dist = np.bincount(n, minlength=4) / len(n)
    np.testing.assert_allclose(
        np.r_[dist, (n >= 2).mean(), all(known), any(known)], values[12:]
    )
    np.testing.assert_allclose([hits.mean(), hits[0].mean()], [values[0], values[4]])


def extract():
    traces = json.loads((ROOT / "maps.json").read_bytes())
    evaluation = json.loads((ROOT / "evaluation.json").read_bytes())
    labels = defaultdict(dict)
    for uid, w, m in masks(trace_ids(traces)):
        labels[str(uid)][w] = m
    packed = {}
    for model, method in zip(BANKS, MODELS, strict=True):
        bank = model.vocabulary()
        for w, fields in evaluation.items():
            for k, row in enumerate(fields[method]):
                t = traces[w][method][k]
                hits, known = measure(w, t, labels, method == "previous")
                inside = surface(bank, w, k)
                check(hits, known, inside, row["values"])
                packed[f"{method}-{w}-{k}"] = np.packbits(
                    np.column_stack([known, hits]), axis=1
                )
        print(method, len(packed), flush=True)
    assert len(packed) == 3 * 379
    np.savez_compressed(ROOT / "sites.npz", **packed)


def unpack(data, method, w, k, inside):
    a = np.unpackbits(data[f"{method}-{w}-{k}"], axis=1, count=1 + int(inside.sum()))
    return a[:, 1:].astype(bool), a[:, 0].astype(bool).tolist()


if __name__ == "__main__":
    extract()
