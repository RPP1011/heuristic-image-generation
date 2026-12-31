"""Evaluate the frozen proposal inventory. This module cannot change any generator."""

from collections import Counter, defaultdict

import numpy as np
import orjson

from discovery.review import SET
from edges.data import ROOT as EARLIER
from knowledge.grounding import masks
from recurrence.data import ROOT as PRIOR
from referents.fit import candidates

from .data import FIXED, ROOT
from .score import save


def audit():
    records = orjson.loads((PRIOR / "fit-scores.json").read_bytes())
    eligible = {w: set(candidates(rows)) for w, rows in records.items()}
    assert set(eligible) == set(SET["words"])
    with np.load(EARLIER / "sources.npz") as f:
        groups = list(
            zip(
                f["names"],
                f["ids"],
                np.unpackbits(f["fields"][:, 0], axis=-1).astype(bool),
                strict=True,
            )
        )
    seen = {int(k) for w, k, _ in groups if w in eligible}
    assert len(groups) == 3052 and seen <= set(map(int, SET["train"]))
    labels = defaultdict(dict)
    for k, w, m in masks(seen):
        labels[str(k)][w] = m
    table = {w: {} for w in eligible}
    for word, uid, field in groups:
        w, k = str(word), str(uid)
        if w not in eligible:
            continue
        info = labels[k]
        target = info.get(w)
        valid = target is not None
        if not valid:
            target = np.zeros_like(field)
        other = (
            np.logical_or.reduce(list(info.values())) if info else np.zeros_like(field)
        )
        assert k not in table[w]
        table[w][k] = [
            k in eligible[w],
            valid,
            int(field.sum()),
            int(target.sum()),
            int((field & target).sum()),
            int((field & other & ~target).sum()),
        ]
    for w, rows in table.items():
        assert set(rows) == set(records[w])
    return table


def qualifies(data, strict):
    _, known, n, area, common, rivals = data
    if not known or min(n, area) == 0:
        return False
    if strict:
        return 4 * common >= 3 * max(n, area) and 10 * rivals <= n
    return 2 * common >= max(n, area)


def summarize(rows):
    poses = {
        name: orjson.loads((path / "base-sources.json").read_bytes())
        for name, path in [("previous", FIXED), ("isolated", ROOT)]
    }
    stats = {}
    for level in ["majority", "strict"]:
        terms = {}
        for w, d in rows.items():
            passed = {k for k, v in d.items() if qualifies(v, level == "strict")}
            pools = {"full": set(d), "eligible": {k for k, v in d.items() if v[0]}}
            counts = {}
            for name, groups in poses.items():
                groups = [set(p["sources"]) for p in groups[w]]
                pools[name] = set.union(*groups)
                assert pools[name] <= pools["eligible"] and all(
                    len(g) == 3 for g in groups
                )
                freq = Counter(len(g & passed) for g in groups)
                counts[name] = [freq[i] for i in range(4)]
            result = {}
            for pool, keys in pools.items():
                a = np.array([d[k] for k in sorted(keys)])
                fracs = a[:, [4, 4, 5]] / np.maximum(1, a[:, [2, 3, 2]])
                result[pool] = [
                    len(keys),
                    int((a[:, 1] == 0).sum()),
                    len(keys & passed),
                    *fracs.mean(0).tolist(),
                ]
            terms[w] = {"counts": counts, "pools": result}
        outcome = {}
        for pool in ["full", "eligible", *poses]:
            a = np.array([t["pools"][pool] for t in terms.values()])
            value = {
                "counts": a[:, :3].sum(0).astype(int).tolist(),
                "terms_by_qualifying_count": np.bincount(
                    a[:, 2].astype(int).clip(0, 3), minlength=4
                ).tolist(),
                "mean_fractions": a[:, 3:].mean(0).tolist(),
            }
            if pool in poses:
                value["poses_by_qualifying_count"] = np.sum(
                    [t["counts"][pool] for t in terms.values()], axis=0
                ).tolist()
            outcome[pool] = value
        stats[level] = {"terms": terms, "summary": outcome}
    return {
        "columns": [
            "observations",
            "unknown",
            "qualified",
            "precision",
            "recall",
            "rival_fraction",
        ],
        "bins": ["zero", "one", "two", "three_or_more"],
        **stats,
    }


if __name__ == "__main__":
    rows = audit()
    save("candidate-rows", rows)
    summary = summarize(rows)
    save("candidates", summary)
    for k in ["majority", "strict"]:
        print(k, summary[k]["summary"])
