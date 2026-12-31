"""Recursive 3D cuts of a frozen decoded point cloud. No reference is needed."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

_MODES = ("axis", "fold", "upright", "height")
_MAIN = ("height", 3)


def _graph(xyz):
    # Directed 12-neighbor graph. A global scale downweights long bridges
    # between components. A pair found in both directions is counted twice.
    k = min(13, len(xyz))
    d, b = cKDTree(xyz).query(xyz, k=k)
    length = max(np.median(d[:, -1]), np.finfo(float).eps)
    a = np.broadcast_to(np.arange(len(xyz))[:, None], b.shape)
    keep = a != b
    return a[keep], b[keep], np.exp(-0.5 * (d[keep] / length) ** 2)


def _cut(ids, features, edge, prior):
    # Sweep every threshold in sorted projection order. Each edge adds
    # crossing weight from the first endpoint until the second enters.
    mask = np.zeros(len(features), dtype=bool)
    mask[ids] = True
    a, b, w = edge
    keep = mask[a] & mask[b]
    a, b, w = a[keep], b[keep], w[keep]
    n = len(ids)
    size = np.arange(1, n)
    minimum = max(1, int(np.ceil(0.16 * n)))
    eligible = (size >= minimum) & (n - size >= minimum)
    rank = np.empty(len(features), int)
    best = np.inf
    order = ids
    cut = n // 2
    for dim, penalty in prior:
        values = features[:, dim]
        sorted_ids = ids[np.argsort(values[ids], kind="stable")]
        rank[sorted_ids] = np.arange(n)
        left = np.minimum(rank[a], rank[b])
        right = np.maximum(rank[a], rank[b])
        crossing = (np.bincount(left, w, n) - np.bincount(right, w, n)).cumsum()[:-1]
        cost = (crossing + 1) * n / (size * (n - size)) * penalty
        cost[~eligible | (np.diff(values[sorted_ids]) == 0)] = np.inf
        k = cost.argmin()
        if cost[k] < best:
            best, order, cut = cost[k], sorted_ids, k + 1
    return order[:cut], order[cut:]


def _hierarchy(xyz, mode, limit):
    xyz = np.asarray(xyz, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError("expected a nonempty finite M x 3 cloud")
    if len(xyz) == 1:
        yield np.zeros(1, dtype=np.int32)
        return
    edge = _graph(xyz)
    offset = np.abs(
        xyz[:, [0, 2]] - np.quantile(xyz[:, [0, 2]], [0.01, 0.99], axis=0).mean(axis=0)
    )
    features = np.column_stack((xyz, offset, np.linalg.norm(offset, axis=1)))
    prior = [(i, 1.0) for i in range(3 if mode == "axis" else 6)]
    if mode == "upright":
        prior[1] = (1, 0.55)
    if mode == "height":
        prior = [(1, 1.0)]
    groups = [np.arange(len(xyz))]
    while len(groups) < min(limit, len(xyz)):
        k = max(range(len(groups)), key=lambda j: len(groups[j]))
        left, right = _cut(groups[k], features, edge, prior)
        groups[k : k + 1] = [left, right]
        labels = np.empty(len(xyz), np.int32)
        for i, ids in enumerate(groups):
            labels[ids] = i
        yield labels


def partition(xyz):
    """Return contiguous group IDs in original point order for one decoded shape."""
    return list(_hierarchy(xyz, *_MAIN))[-1]


def _evaluate(split):
    import h5py

    from .edits import score
    from .fetch import ROOT
    from .program import WEIGHTS, Vocabulary, points, unpack

    source = json.loads(Path(f"run/assembly_{split}.json").read_text())["cases"]
    with np.load(WEIGHTS) as weights:
        vocab = Vocabulary(weights, "learned")
    rows = []
    with h5py.File(ROOT / f"{split}0.h5") as f:
        for case in source:
            i = case["id"]
            code = unpack(bytes.fromhex(case["trace"]["learned"]["hex"]))
            xyz, idx = points(vocab.decode(code))
            if split == "val":
                proposals = {
                    f"{name}_{k}": groups
                    for name in _MODES
                    for k, groups in enumerate(_hierarchy(xyz, name, 4), 2)
                }
            else:
                order = np.argsort(xyz[:, 1], kind="stable")
                tertiles = np.empty(len(xyz), np.int32)
                tertiles[order] = 3 * np.arange(len(xyz)) // len(xyz)
                tree4 = vocab.groups[idx] // 8
                # The previous tree has only 2^d fixed cuts. Split the
                # more populated half to create a three-group comparison.
                if (tree4 < 2).sum() * 2 >= len(tree4):
                    tree3 = np.minimum(tree4, 2)
                else:
                    tree3 = np.maximum(tree4.astype(int) - 1, 0)
                proposals = {
                    "partition": partition(xyz),
                    "height_4": list(_hierarchy(xyz, "height", 4))[-1],
                    "tertiles": tertiles,
                    "tree_3": tree3,
                }
            proposals["tree"] = vocab.groups[idx] // 8
            ref, labels = f["data"][i], f["seg"][i]
            scores = {
                key: score(ref, labels, xyz, ids) for key, ids in proposals.items()
            }
            if (
                abs(
                    scores["tree"]["group_iou"]
                    - case["scores"]["learned"]["4"]["group_iou"]
                )
                > 1e-10
            ):
                raise ValueError("frozen replay changed")
            rows.append({"id": i, "scores": scores})
    return rows


def _summary(rows):
    idx = np.random.default_rng(441).integers(len(rows), size=(10000, len(rows)))
    out = {}
    for name in rows[0]["scores"]:
        data = [r["scores"][name] for r in rows]
        entry = {key: float(np.mean([r[key] for r in data])) for key in data[0]}
        method = np.array([r["group_iou"] for r in data])
        tree = np.array([r["scores"]["tree"]["group_iou"] for r in rows])
        near = np.array([r["nearest_iou"] for r in data])
        comparisons = {"tree": tree, "nearest": near}
        if name == "partition":
            for control in ("tertiles", "tree_3"):
                comparisons[control] = np.array(
                    [r["scores"][control]["group_iou"] for r in rows]
                )
        for control, other in comparisons.items():
            delta = method - other
            entry["vs_" + control] = {
                "gain": float(delta.mean()),
                "wins": int((delta > 0).sum()),
                "interval": np.quantile(
                    delta[idx].mean(axis=1), [0.025, 0.975]
                ).tolist(),
            }
        out[name] = entry
    return out


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    path = Path("cache/assembly/partition_val.json")
    if not args.confirm:
        rows = _evaluate("val")
        stats = _summary(rows)
        path.write_text(json.dumps({"summary": stats, "cases": rows}, allow_nan=False))
        for name, entry in stats.items():
            print(name, entry["group_iou"], entry["nearest_iou"])
        return
    val = json.loads(path.read_text())
    if len(val["cases"]) != 24:
        raise ValueError("expected 24 validation identities")
    winner = max(
        (k for k in val["summary"] if k != "tree"),
        key=lambda k: val["summary"][k]["group_iou"],
    )
    if winner != f"{_MAIN[0]}_{_MAIN[1]}":
        raise ValueError("validation winner differs from frozen method")
    rows = _evaluate("test")
    if len(rows) != 128:
        raise ValueError("expected 128 previously evaluated programs")
    stats = _summary(rows)
    selected = stats["partition"]
    passed = all(
        selected[k]["gain"] >= 0.03 and selected[k]["interval"][0] > 0
        for k in ("vs_tree", "vs_nearest")
    )
    report = {
        "method": winner,
        "gate_pass": passed,
        "beats_tertiles": selected["vs_tertiles"]["interval"][0] > 0,
        "validation": val,
        "summary": stats,
        "cases": rows,
    }
    Path("run/assembly_partition.json").write_text(
        json.dumps(report, indent=1, allow_nan=False) + "\n"
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
