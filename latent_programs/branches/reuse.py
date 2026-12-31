"""Held-out within-photo test of repeated, active pattern IDs. No fitting.

Given a foreground anchor, which of two other occurrences lies in the same
instance mask? Masks build evaluation triplets only. The tree never sees one.
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from branches.affinity import PATH
from branches.tree import group, index
from codec import heldout

METHODS = ("tree", "distance", "rgb")
SUBSETS = ("matched", "equal_distance", "matched_rgb")
TOLERANCE = 0.5
SEED = 7491


def triplets(grid, mask, image):
    """One closest radial match per eligible anchor, independent of RGB and tree."""
    cells = grid.reshape(-1, 5)
    foreground = mask.ravel()
    w = grid.shape[1]
    # A zero-gain ID has no decoded effect. Permute once per image to break
    # equal matching costs without giving a preference to row-major positions.
    active = np.random.default_rng(SEED + int(image)).permutation(
        np.flatnonzero(cells[:, 4] > 0)
    )
    by_id = {}
    for i in active:
        by_id.setdefault(cells[i, 3], []).append(i)
    anchors = 0
    chosen = []
    for same in by_id.values():
        if len(same) < 3:
            continue
        ids = np.asarray(same)
        inside = foreground[ids]
        pos, neg = ids[inside], ids[~inside]
        if len(pos) < 2 or not len(neg):
            continue
        anchors += len(pos)
        for a in pos:
            y, x = divmod(a, w)
            d = np.sqrt((ids // w - y) ** 2 + (ids % w - x) ** 2)
            gap = abs(d[inside, None] - d[~inside])
            gap[pos == a] = np.inf
            best = gap.argmin()
            if gap.flat[best] <= TOLERANCE:
                i, j = divmod(best, len(neg))
                chosen.append((a, pos[i], neg[j]))
    return anchors, np.array(chosen, dtype=np.intp).reshape(-1, 3)


def common_area(children, first, second):
    """Area of each lowest common ancestor. A parent always has a larger ID."""
    parents, area = index(children)
    a, b = first.copy(), second.copy()
    while (a != b).any():
        left, right = a < b, b < a
        a[left] = parents[a[left]]
        b[right] = parents[b[right]]
    return area[a]


def scores(grid, children, triples):
    """Compare distances to positive and negative. Each tie gets half credit."""
    a = triples[:, 0]
    b = triples[:, 1:]
    coords = np.indices(grid.shape[:2]).reshape(2, -1).T
    rgb = grid[..., :3].reshape(-1, 3).astype(int)

    def squared(values):
        return ((values[b] - values[a, None]) ** 2).sum(axis=2)

    distances = {
        "tree": common_area(children, np.repeat(a, 2), b.ravel()).reshape(-1, 2),
        "distance": squared(coords),
        "rgb": squared(rgb),
    }
    subsets = {
        "matched": np.ones(len(a), bool),
        "equal_distance": distances["distance"][:, 0] == distances["distance"][:, 1],
        "matched_rgb": abs(np.diff(np.sqrt(distances["rgb"]), axis=1).ravel()) <= 1,
    }
    report = {}
    for name, keep in subsets.items():
        row = {"trials": int(keep.sum())}
        for method, ds in distances.items():
            pos, neg = ds[keep].T
            row[method] = {
                "wins": int((pos < neg).sum()),
                "ties": int((pos == neg).sum()),
            }
        report[name] = row
    return report


def evaluate(job):
    i, grid, annotation, mask = job
    available, matches = triplets(grid, mask, i)
    children = group(grid, book, params, tree_kind)
    return {
        "image": int(i),
        "annotation": int(annotation),
        "anchors": available,
        "patterns": int(np.unique(grid[..., 3].ravel()[matches[:, 0]]).size),
        **scores(grid, children, matches),
    }


def summarize(rows, subset):
    """Report pooled counts and equal-image averages with paired resampling."""
    valid = [r[subset] for r in rows if r[subset]["trials"]]
    total = sum(r["trials"] for r in valid)
    out = {"images": len(valid), "trials": total, "chance": 0.5}
    rng = np.random.default_rng(SEED)
    values = {}
    for method in METHODS:
        wins = sum(r[method]["wins"] for r in valid)
        ties = sum(r[method]["ties"] for r in valid)
        rates = np.array(
            [(r[method]["wins"] + 0.5 * r[method]["ties"]) / r["trials"] for r in valid]
        )
        values[method] = rates
        out[method] = {
            "wins": wins,
            "ties": ties,
            "losses": total - wins - ties,
            "pooled_accuracy": (wins + 0.5 * ties) / total if total else None,
            "image_accuracy": float(rates.mean()) if total else None,
        }
    if len(valid) >= 2:
        boot = rng.integers(len(valid), size=(2000, len(valid)))
        for method in ("distance", "rgb", "chance"):
            delta = values["tree"] - values.get(method, 0.5)
            out["tree_minus_" + method] = {
                "mean": float(delta.mean()),
                "ci95": np.percentile(delta[boot].mean(1), [2.5, 97.5]).tolist(),
            }
    return out


def load(mode):
    global book, params, tree_kind
    tree_kind = mode
    book = np.load("run/book.npy")
    with np.load(PATH) as z:
        params = dict(z)


def main(limit, workers, mode="full"):
    from branches.study import masks

    with np.load("cache/scenery/samples.npz") as data:
        keep = heldout(data["ids"])
        ids, grids = data["ids"][keep], data["grids"][keep]
    if len(set(ids.tolist())) != len(ids):
        raise ValueError("Duplicate held-out photo")
    targets = dict(masks(set(ids.tolist())))
    jobs = [
        (i, grid, targets[i][0], targets[i][3])
        for i, grid in zip(ids, grids, strict=True)
        if i in targets
    ]
    if limit:
        jobs = jobs[:limit]
    print(
        "held out",
        len(ids),
        "eligible",
        len(targets),
        "evaluating",
        len(jobs),
        flush=True,
    )
    with Pool(workers, initializer=load, initargs=(mode,)) as pool:
        rows = pool.map(evaluate, jobs, chunksize=4)
    result = {
        "heldout": len(ids),
        "eligible": len(targets),
        "evaluated": len(rows),
        "anchors": sum(r["anchors"] for r in rows),
        "seed": SEED,
        "protocol": "First eligible photos in held-out cache order. Positive gain on all 3 cells, same ID. Per foreground anchor choose an inside/outside pair minimizing radial distance gap <=0.5 cells. Smaller LCA area, squared spatial distance or squared RGB5 distance wins. Half credit for ties. Equal-distance subset uses identical squared spatial distances. Matched-RGB subset additionally requires RGB5 distance gap <=1 within the main sample. Paired 95% intervals resample photos 2000 times.",
        "summary": {s: summarize(rows, s) for s in SUBSETS},
        "rows": rows,
    }
    Path(
        "run/branch_reuse.json" if mode == "full" else "run/branch_reuse_color.json"
    ).write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--limit", type=int, default=256, help="eligible photo count, 0 for all"
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--mode", choices=["full", "color"], default="full")
    opts = parser.parse_args()
    if opts.limit < 0 or opts.workers < 1:
        parser.error("Use a nonnegative limit and positive worker count")
    main(opts.limit, opts.workers, opts.mode)
