"""Replay a fixed point selection after rendering, re-encoding and regrouping.

Run OPENBLAS_NUM_THREADS=1 python -m branches.rediscover. IoU is measured
against the originally selected cells. It measures consistency of an edit
address, with no assumption that a selected region is a semantic object.
"""

import json
from pathlib import Path

import numpy as np

import codec
from branches.affinity import PATH
from branches.coordinates import Coordinates
from branches.tree import at_area, group, index, select

BUDGET = 64
DELTA = [6, -3, 4]
CASES = ("no_edit", "color")
METHODS = ("frozen", "same_node", "point_64", "point_area")


def _result(children, node, original, leaf):
    cells = select(children, [node])
    intersection = int((cells & original).sum())
    union = int((cells | original).sum())
    return {
        "node": int(node),
        "area": int(cells.sum()),
        "contains_anchor": bool(cells[leaf]),
        "intersection": intersection,
        "union": union,
        "iou": intersection / union,
    }


def compare(original_tree, rebuilt_tree, node, leaf, budget):
    """Replay the stored ID or choose an ancestor using only point and size."""
    original = select(original_tree, [node])
    parents, areas = index(rebuilt_tree)
    same_budget = at_area(parents, areas, leaf, budget)
    same_area = at_area(parents, areas, leaf, int(original.sum()))
    return {
        "frozen": _result(original_tree, node, original, leaf),
        "same_node": _result(rebuilt_tree, node, original, leaf),
        "point_64": _result(rebuilt_tree, same_budget, original, leaf),
        "point_area": _result(rebuilt_tree, same_area, original, leaf),
    }


def replay(grid, book, params, budget=BUDGET, mode="full"):
    h, w = grid.shape[:2]
    leaf = (h // 2) * w + w // 2
    tree = group(grid, book, params, mode)
    parents, area = index(tree)
    node = at_area(parents, area, leaf, budget)
    state = Coordinates(grid, tree)
    row = {"leaf": leaf, "node": node, "area": int(area[node])}
    for case in CASES:
        edit = state if case == "no_edit" else state.shift(node, DELTA)
        intended = edit.decode()
        rendered = np.rint(codec.render(intended[None], book)).astype(np.uint8)
        recovered = codec.encode(rendered, book)[0]
        rebuilt = group(recovered, book, params, mode)
        row[case] = compare(edit.children, rebuilt, node, leaf, budget)
        row[case]["changed_codes"] = int((recovered != intended).any(axis=-1).sum())
    return row


def _stats(rows, case, method):
    results = [r[case][method] for r in rows]
    iou = np.array([r["iou"] for r in results])
    return {
        "mean": float(iou.mean()),
        "median": float(np.median(iou)),
        "below_half": float((iou < 0.5).mean()),
        "below_half_count": int((iou < 0.5).sum()),
        "disjoint_count": int((iou == 0).sum()),
        "anchor_lost_count": sum(not r["contains_anchor"] for r in results),
        "exact_count": int((iou == 1).sum()),
        "worst_iou": float(iou.min()),
        "worst_image": rows[int(iou.argmin())]["image"] if iou.min() < 1 else None,
    }


def main(mode="full"):
    with np.load("cache/scenery/examples.npz") as data:
        ids, grids = data["ids"], data["grid"]
    if (
        grids.shape != (192, 32, 32, 5)
        or len(np.unique(ids)) != 192
        or not codec.heldout(ids).all()
    ):
        raise ValueError("expected the 192 distinct held-out example grids")
    with np.load(PATH) as data:
        params = {mode: data[mode]}
    book = np.load("run/book.npy")
    rows = []
    for image, grid in zip(ids, grids, strict=True):
        rows.append({"image": int(image), **replay(grid, book, params, mode=mode)})
        if len(rows) % 48 == 0:
            print(f"{len(rows)}/{len(ids)}", flush=True)
    summary = {
        case: {method: _stats(rows, case, method) for method in METHODS}
        for case in CASES
    }
    document = {
        "n": len(rows),
        "leaf": 528,
        "budget": BUDGET,
        "color_delta": DELTA,
        "metric": "IoU of leaf sets against the original center selection before the edit. No semantic labels.",
        "protocol": f"Apply a shift or identity on the original tree. Render the full grid, round to uint8, re-encode, and rebuild using {mode} affinities.",
        "methods": {
            "frozen": "Use the saved tree and node. Exact by construction.",
            "same_node": "Look up the same numeric node ID in the rebuilt tree.",
            "point_64": "Choose the rebuilt ancestor closest in log area to 64 at the same leaf.",
            "point_area": "Choose the rebuilt ancestor closest in log area to the original selected cell count at the same leaf.",
        },
        "summary": summary,
        "rows": rows,
    }
    Path(
        "run/branch_rediscover.json"
        if mode == "full"
        else "run/branch_rediscover_color.json"
    ).write_text(json.dumps(document, allow_nan=False, separators=(",", ":")) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
    main("color")
