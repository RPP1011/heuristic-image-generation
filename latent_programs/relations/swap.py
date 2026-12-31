"""Condition on both nouns in order and permute only held-out connecting phrases."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from relations.rules import Rules, terms


def assess(rows, rules, seed=911):
    groups = defaultdict(list)
    for r in rows:
        groups[r["a"], r["b"]].append(r)
    rng = np.random.default_rng(seed)
    draws = 1999
    total = np.zeros((draws + 1, 2))
    accepted = []
    ids = set()
    for (a, b), subset in sorted(groups.items()):
        n = len(subset)
        if len({r["bridge"] for r in subset}) < 2:
            continue
        ids.update(r["image"] for r in subset)
        logits = np.stack(
            [
                sum(
                    rules.table[k] for k in terms(a, b, r["bridge"]) if k in rules.table
                )
                for r in subset
            ]
        )
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        target = np.array([r["target"] for r in subset])
        label = np.array([r["id"] for r in subset])
        bits = -np.log2(p[:, label].T)
        error = abs(target[:, None, :] - (p @ rules.centers)[None, :, :]).mean(2)
        assert np.allclose(bits.diagonal(), [r["loss"]["combined"][0] for r in subset])
        assert np.allclose(error.diagonal(), [r["loss"]["combined"][1] for r in subset])
        perm = rng.permuted(np.tile(np.arange(n), (draws + 1, 1)), axis=1)
        perm[0] = np.arange(n)
        for i, values in enumerate((bits, error)):
            total[:, i] += values[np.arange(n), perm].sum(1)
        accepted.append(
            {
                "a": a,
                "b": b,
                "n": n,
                "bits": float(np.trace(bits) / n),
                "random_bits": float(bits.mean()),
                "mae": float(np.trace(error) / n),
                "random_mae": float(error.mean()),
            }
        )
    count = sum(r["n"] for r in accepted)
    if not count:
        raise ValueError("no varying connections")
    total /= count
    return {
        "n": count,
        "pairs": len(accepted),
        "images": len(ids),
        "permutations": draws,
        "actual": total[0].tolist(),
        "permuted": total[1:].mean(0).tolist(),
        "p": ((total <= total[0]).mean(0)).tolist(),
        "groups": accepted,
    }


if __name__ == "__main__":
    rows = list(
        map(json.loads, Path("run/relation_trials.jsonl").read_text().splitlines())
    )
    rules = Rules()
    for r in rows:
        assert (
            rules.predict(r["a"], r["b"], r["bridge"])["template"]
            == r["pred"]["combined"]
        )
    result = {}
    for split in ["ordinary", "novel"]:
        v = assess([r for r in rows if r["split"] == split], rules)
        print(split, {k: x for k, x in v.items() if k != "groups"})
        result[split] = v
    Path("run/relation_swap.json").write_text(json.dumps(result, indent=2) + "\n")
