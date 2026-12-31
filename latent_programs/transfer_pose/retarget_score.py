"""Score the same anonymous retargeting procedure across all twelve pairs."""

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from motion.front import draw
from tree.evaluate import appearance, iou, point_target, project
from tree.fit import ROOT as TREE
from tree.probe import select

from .commands import readings
from .read import DEV, HELD, ROOT, Decoder
from .retarget import apply, mapping


def programs(source, target):
    src, dst = select(source)[0], select(target)[0]
    q = readings(source)
    ways = {}
    for method in ("tree", "slot", "size", "literal", "still"):
        idx = mapping(src, dst, method if method in ("slot", "size") else "tree")
        code = dst["codes"].copy()
        if method == "literal":
            code[idx >= 0] = src["codes"][idx[idx >= 0]]
        if method == "still":
            idx[:] = -1
        values = apply(q, idx)
        dec = Decoder({**dst, "codes": code}, limit=0)
        ways[method] = (idx, values, [dec.forward(v / 255) for v in values])
    return dst, ways


def evaluate(pair):
    source, target = pair
    m, ways = programs(source, target)
    enc, f = appearance(target, m)
    with np.load(TREE / f"{target}_eval.npz") as ref:
        links = ref["links"][tuple(m["indices"])]
        moved = ref["owners"][:, links].any(0)
    with np.load(ROOT / f"to_{source}_{target}.npz") as test:
        gold = dict(test)
    cams = [project(cam, f) for cam in gold["cameras"]]
    truth = [point_target(m["points"][:, :3], links, T) for T in gold["poses"]]
    scores = {}
    for method, (idx, values, series) in ways.items():
        mm = [
            np.linalg.norm(p[moved] - r[moved], axis=1).mean() * 1000
            for p, r in zip(series, truth, strict=True)
        ]
        mae = []
        iou_values = []
        for j, cam in enumerate(cams):
            frame = 5 * (j // 3)
            image, mask = draw(series[frame], enc, cam)
            fg = gold["mask"][j]
            mae.append(np.abs(image.astype(float) - gold["rgb"][j])[fg].mean())
            iou_values.append(iou(mask, fg))
        scores[method] = {
            "map": idx.tolist(),
            "codes": values.tolist(),
            "mm": float(np.mean(mm)),
            "rgb": float(np.mean(mae)),
            "silhouette": float(np.mean(iou_values)),
            "control": float(np.abs(values / 255 - gold["values"]).mean()),
        }
    return {
        "source": source,
        "target": target,
        "same_family": len(readings(source)[0]) == len(m["parent"]),
        "scores": scores,
    }


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(evaluate, product(DEV, HELD)))
    summary = {}
    for group, flag in [("same", True), ("cross", False)]:
        group_rows = [r["scores"] for r in rows if r["same_family"] == flag]
        summary[group] = {
            method: {
                k: float(np.mean([r[method][k] for r in group_rows]))
                for k in ("mm", "rgb", "silhouette", "control")
            }
            for method in group_rows[0]
        }
    print(summary)
    Path("run/pose_retarget.json").write_text(
        json.dumps({"summary": summary, "pairs": rows}, indent=2, allow_nan=False)
        + "\n"
    )
