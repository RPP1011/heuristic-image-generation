"""Score frozen activations against annotations. Keep this outside generation."""

import json
from collections import defaultdict

import numpy as np
import orjson

from discovery.hidden import interval
from discovery.review import SET
from knowledge.grounding import masks
from provenance.trace import digest
from recurrence.score import auc

from .data import CACHE, PANELS, ROOT
from .filters import METHODS, panel
from .score import save


def summarize(rows):
    out = {
        "methods": METHODS,
        "n": len(rows),
        "no_target": sum(r[3] is None for r in rows),
        "no_competition": sum(r[3] is not None and r[4] is None for r in rows),
    }
    for i, k in enumerate(["activation", "target", "competing"], 2):
        d = defaultdict(list)
        for r in rows:
            if r[i] is not None:
                d[r[1]].append(r[i])
        means = {w: np.mean(v, 0).tolist() for w, v in sorted(d.items())}
        x = np.array(list(means.values()))
        out[k] = {
            "events": sum(map(len, d.values())),
            "words": len(d),
            "by_word": means,
            "values": interval(x),
        }
        if i != 2:
            out[k]["actual_minus_alternatives"] = interval(x[:, [2]] - x)
    out["features"] = [
        "generic_rms",
        "specific_rms",
        "actual_rms",
        "cosine_to_generic",
        "clip_fraction",
        "angle_rms",
        "contrast_rms",
        "light_rms",
    ]
    return out


def evaluate(name, labels):
    rows = []
    a = np.load(CACHE / (name + "-filters.npy"), mmap_mode="r")
    assert (
        digest(a)
        == json.loads((ROOT / "filter-hashes.json").read_bytes())[name]["hash"]
    )
    for (uid, w), scores in zip(panel(name), a, strict=True):
        if w not in SET["words"]:
            continue
        raw = scores.astype(float) / 4096
        b, _, t, u = raw[:4]

        def rms(x):
            return float(np.sqrt(np.mean(x * x)))

        info = [
            rms(b),
            rms(u),
            rms(t),
            float((b * t).mean() / max(1e-9, rms(b) * rms(t))),
            float((abs(t) > 1.65).mean()),
            *[rms(t - r) for r in raw[4:7]],
        ]
        plain = other = None
        known = labels.get(uid, {})
        if w in known:
            y = known[w]
            others = [v for key, v in known.items() if key != w]
            if y.any() and not y.all():
                plain = [auc(s, y, ~y) for s in scores]
            if others:
                z = np.logical_or.reduce(others)
                if (y & ~z).any() and (z & ~y).any():
                    other = [auc(s, y & ~z, z & ~y) for s in scores]
        rows.append([uid, w, info, plain, other])
    (ROOT / (name + "-activations.json")).write_bytes(orjson.dumps(rows) + b"\n")
    d = summarize(rows)
    save(name + "-filters", d)
    print(name, d["n"], d["no_target"], d["competing"]["events"])
    for k in ("activation", "target", "competing"):
        print(k, np.round(np.array(d[k]["values"])[:, 0], 4), flush=True)


def run():
    ids = {int(uid) for name in PANELS for uid, _ in panel(name)}
    labels = defaultdict(dict)
    for uid, w, m in masks(ids):
        labels[str(uid)][w] = m
    for name in PANELS:
        evaluate(name, labels)


if __name__ == "__main__":
    run()
