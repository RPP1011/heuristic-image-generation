"""Summarize repeated family tuples as conditional rules and locate counterexamples."""

import json

import numpy as np

from compositions import PLACE, RADII, members
from train_groups import CACHE, RUN


def mine(table, support, unseen):
    keys = np.arange(65536)[:, None] // PLACE % 16
    rows = []
    for slot in range(4):

        def counts(a, slot=slot):
            return np.moveaxis(a.reshape((16,) * 4), slot, -1).reshape(-1, 16)

        fit = counts(table)
        test = counts(unseen)
        distinct = counts(support)
        freq = fit.sum(1)
        mode = fit.argmax(1)
        winner = fit.max(1)
        base = fit.sum(0) / fit.sum()
        conf = winner / np.maximum(1, freq)
        # Require evidence from at least 100 training sources for the predicted tuple.
        allowed = (
            (freq >= 1000)
            & (distinct[np.arange(len(fit)), mode] >= 100)
            & (conf > base[mode])
        )
        improvement = (conf - base[mode]) * np.log1p(freq)
        keys_by_slot = counts(np.arange(65536))
        for idx in np.flatnonzero(allowed):
            y = mode[idx]
            key = keys_by_slot[idx, y]
            pattern = keys[key].tolist()
            if len(set(pattern)) < 2:
                continue
            rows.append(
                {
                    "rule": pattern,
                    "slot": slot,
                    "rank": float(improvement[idx]),
                    "training_count": int(freq[idx]),
                    "matches": int(winner[idx]),
                    "source_support": int(distinct[idx, y]),
                    "fit_probability": float(conf[idx]),
                    "marginal": float(base[y]),
                    "test_count": int(test[idx].sum()),
                    "test_matches": int(test[idx, y]),
                }
            )
    return sorted(rows, key=lambda z: -z["rank"])[:12]


def main():
    with np.load(RUN / "groups.npz") as f:
        group, tables, support = f["group"], f["tables"], f["support"]
    trials = np.load(RUN / "group_trials.npz")
    ids = trials["sources"]
    host = {}
    for path in sorted(CACHE.glob("grid*.npz")):
        with np.load(path) as f:
            keys = f["source"]
            mask = np.isin(keys, ids)
            host.update(zip(keys[mask], f["code"][mask], strict=False))
    data = np.stack([host[i] for i in ids]).reshape(len(ids), 1024, 5)
    rules = {}
    for r, t, s in zip(RADII, tables, support, strict=False):
        cells = members(np.flatnonzero((np.arange(1024) & (33 * r)) == 0), r)
        valid = (data[..., 4][:, cells] > 0).all(2)
        seen = group[data[..., 3]][:, cells] @ PLACE
        counts = np.bincount(seen[valid], minlength=65536)
        rows = mine(t, s, counts)
        print(r, rows[:1])
        # Include a hit and miss for the top training-ranked rule when available.
        if rows:
            rule = rows[0]
            j = rule["slot"]
            key = np.array(rule["rule"]) @ PLACE
            applies = (
                seen - (seen // PLACE[j] % 16) * PLACE[j]
                == key - rule["rule"][j] * PLACE[j]
            ) & valid
            for label, ok in [("hit", seen == key), ("miss", seen != key)]:
                pos = np.argwhere(applies & ok)
                if len(pos):
                    a, b = pos[0]
                    rule[label] = {
                        "source": int(ids[a]),
                        "cells": cells[b].tolist(),
                        "code": data[a, cells[b]].tolist(),
                    }
        rules[r] = rows
    (RUN / "rulebook.json").write_text(json.dumps(rules, indent=2) + "\n")


if __name__ == "__main__":
    main()
