"""Induce a grammar of conditional rules on the existing training counts, with masked rows."""

import json
from pathlib import Path

import numpy as np

from compositions import members
from rule_program import (
    KEYS,
    OPS,
    SCALES,
    apply,
    correction,
    expand,
    learn_leaves,
    normalize,
    partitions,
    pretty,
    terminals,
)

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
RUN = ROOT / "run"
PENALTY = 0.00035
WIDTH = 8
DEPTH = 4


def size(tree):
    if isinstance(tree, str):
        return 0
    return 1 + size(tree[1]) + size(tree[2])


def bits(counts, p):
    return -float((counts * np.log2(p)).sum() / counts.sum())


def induce(table, split=None):
    """No validation images or hidden-context counts are accepted as program inputs."""
    fit, dev, _ = partitions() if split is None else split
    counts = table.reshape(-1, 16)[dev]
    leaves = learn_leaves(table, fit)
    atoms = terminals(leaves, KEYS[dev])
    pool = atoms.copy()
    frontier = list(pool)
    history = []

    def rank(tree, pred):
        return bits(counts, pred) + PENALTY * size(tree)

    chosen = min(pool, key=lambda k: rank(k, pool[k]))

    def record(depth, trials):
        history.append(
            {
                "depth": depth,
                "candidates": trials,
                "tree": chosen,
                "expression": pretty(chosen),
                "operators": size(chosen),
                "dev_bits": bits(counts, pool[chosen]),
            }
        )

    record(0, len(pool))
    for d in range(1, DEPTH + 1):
        found = {}
        # Both arguments may themselves have emitted whole sets of rules in an earlier round.
        for a in frontier:
            for b in pool:
                if a == b:
                    continue
                for op in OPS:
                    for x, y in [(a, b), (b, a)] if op == "contrast" else [(a, b)]:
                        if op != "contrast" and b in frontier and pretty(a) > pretty(b):
                            continue
                        t = (op, x, y)
                        if size(t) > 9:
                            continue
                        p = apply(op, pool[x], pool[y], atoms[correction(x, y)])
                        found[t] = (rank(t, p), p)
        if not found:
            break
        frontier = []
        # Deduplicate algebraically identical expressions on the development bindings.
        for t in sorted(found, key=lambda u: found[u][0]):
            pred = found[t][1]
            if any(np.allclose(pred, a, atol=1e-10, rtol=1e-8) for a in pool.values()):
                continue
            frontier.append(t)
            pool[t] = pred
            if found[t][0] < rank(chosen, pool[chosen]):
                chosen = t
            if len(frontier) == WIDTH:
                break
        record(d, len(found))
        if not frontier:
            break
    return chosen, history


def cases(group):
    with np.load(CACHE / "val_grid.npz") as data:
        ids = data["ids"]
        classes = group[data["labels"]].reshape(len(ids), 1024)
        active = data["gain"].reshape(len(ids), 1024) > 0
    assert len(set(ids)) == 4952
    for r in SCALES:
        cells = members(np.flatnonzero((np.arange(1024) & (r * 33)) == 0), r)
        valid = active[:, cells].all(2)
        places = np.argwhere(valid)
        entries = classes[:, cells][valid]
        keys = entries[:, :3] @ np.array([256, 16, 1])
        yield keys, entries[:, 3], places[:, 0]


def baselines(table, visible):
    leaves = learn_leaves(table, visible)
    p = terminals(leaves, KEYS)
    pair = (p["AB"] + p["AC"] + p["BC"]) / 3
    single = normalize(p["A"] * p["B"] * p["C"] / p["prior"] ** 2)
    # A fixed interaction model, useful as a stronger hand-written test of program search.
    kirkwood = normalize(
        p["AB"] * p["AC"] * p["BC"] * p["prior"] / (p["A"] * p["B"] * p["C"])
    )
    return leaves, {
        "prior": p["prior"],
        "single_product": single,
        "pair_mean": pair,
        "pair_product": kirkwood,
    }


def score(counts, p):
    rows = counts.sum(1)
    keep = rows > 0
    right = counts[np.arange(len(p)), p.argmax(1)]
    return {
        "bits": bits(counts, p),
        "top1": float(right.sum() / rows.sum()),
        "macro_bits": float(
            (-(counts[keep] * np.log2(p[keep])).sum(1) / rows[keep]).mean()
        ),
    }


def interval(differences, tally):
    rng = np.random.default_rng(43)
    ratios = []
    for _ in range(20):
        i = rng.integers(len(tally), size=(100, len(tally)))
        ratios.extend(differences[i].sum(1) / tally[i].sum(1))
    return np.percentile(ratios, [2.5, 97.5]).tolist()


def evaluate(table, r, chosen, history, rows):
    fit, dev, hidden = partitions()
    visible = np.r_[fit, dev]
    leaves, p = baselines(table, visible)
    for h in history:
        p["depth_" + str(h["depth"])] = expand(h["tree"], leaves, KEYS)
    p["generated"] = expand(chosen, leaves, KEYS)
    # This last comparator has privileged access to all training rows. Never an input to search.
    p["full_lookup_reference"] = normalize(table.reshape(-1, 16) + 32 * p["pair_mean"])
    x, y, images = rows
    unseen = np.isin(x, hidden)
    matrix = np.bincount(16 * x + y, minlength=65536).reshape(-1, 16)
    results = {}
    for name, idx in [("hidden", hidden), ("all", np.arange(4096))]:
        results[name] = {k: score(matrix[idx], prob[idx]) for k, prob in p.items()}
    x, y, images = x[unseen], y[unseen], images[unseen]
    tally = np.bincount(images, minlength=4952)
    ci = {}
    for base in ("pair_mean", "pair_product", "depth_1"):
        diff = np.log2(p[base][x, y] / p["generated"][x, y])
        ci[base] = interval(np.bincount(images, weights=diff, minlength=4952), tally)
    # Keep rule-level validation outcomes distinct from inference weights.
    meta = {
        "radius": r,
        "hidden_queries": len(x),
        "images": int((tally > 0).sum()),
        "hidden_types": int((matrix[hidden].sum(1) > 0).sum()),
        "scores": results,
        "generated_minus_baseline_bits_ci": ci,
    }
    print(
        r,
        len(x),
        {k: round(v["bits"], 5) for k, v in results["hidden"].items()},
        flush=True,
    )
    return leaves, matrix, meta


def main():
    # The smaller file contains exactly the same group IDs and count tables as groups.npz.
    source = RUN / "groups.npz"
    with np.load(source if source.exists() else CACHE / "table.npz") as f:
        group, tables = f["group"], f["tables"].astype(np.int64)
    chosen, history = induce(tables[0])
    print(
        *[(h["depth"], h["dev_bits"], h["expression"]) for h in history],
        sep="\n",
        flush=True,
    )
    saved = {}
    stats = []
    matrices = []
    for r, t, rows in zip(SCALES, tables, cases(group), strict=True):
        leaves, matrix, m = evaluate(t, r, chosen, history, rows)
        stats.append(m)
        matrices.append(matrix)
        saved.update({f"r{r}_{k}": v for k, v in leaves.items()})
    np.savez_compressed(RUN / "generator.npz", **saved)
    np.savez_compressed(
        RUN / "generator_validation.npz", counts=np.array(matrices, dtype=np.int32)
    )
    report = {
        "tree": chosen,
        "history": history,
        "scales": stats,
        "penalty": PENALTY,
        "width": WIDTH,
    }
    (RUN / "generator.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
