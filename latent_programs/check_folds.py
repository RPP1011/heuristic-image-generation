"""Exploratory robustness run. Rotate the original mask through all four quarters."""

import json

import numpy as np

from discover_programs import CACHE, RUN, SCALES, baselines, induce, score
from rule_program import KEYS, expand, partitions


def folds():
    fit, dev, hidden = partitions()
    order = np.r_[hidden, dev, fit]
    for offset in range(4):
        arr = np.roll(order, -1024 * offset)
        yield arr[1792:], arr[1024:1792], arr[:1024]


def main():
    source = RUN / "groups.npz"
    with np.load(source if source.exists() else CACHE / "table.npz") as f:
        tables = f["tables"].astype(np.int64)
    val = np.load(RUN / "generator_validation.npz")["counts"]
    summary = []
    held = [{} for _ in SCALES]
    for i, split in enumerate(folds()):
        fit, dev, hidden = split
        tree, history = induce(tables[0], split)
        print(i, history[-1]["expression"], flush=True)
        metrics = []
        for j, t in enumerate(tables):
            leaves, p = baselines(t, np.r_[fit, dev])
            for h in history:
                p["depth_" + str(h["depth"])] = expand(h["tree"], leaves, KEYS)
            p["generated"] = expand(tree, leaves, KEYS)
            for name, pred in p.items():
                if name not in held[j]:
                    held[j][name] = np.zeros_like(pred)
                held[j][name][hidden] = pred[hidden]
            metrics.append(
                {name: score(val[j, hidden], pred[hidden]) for name, pred in p.items()}
            )
        summary.append({"fold": i, "history": history, "scales": metrics})
    combined = []
    for j, r in enumerate(SCALES):
        total = {k: score(val[j], p) for k, p in held[j].items()}
        combined.append({"radius": r, "queries": int(val[j].sum()), "scores": total})
        print(r, total, flush=True)
    (RUN / "folds.json").write_text(
        json.dumps({"folds": summary, "combined": combined}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
