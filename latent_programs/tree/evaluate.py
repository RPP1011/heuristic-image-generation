"""Compare hidden simultaneous motion, projected images and per-control marks."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from joints.draw import camera, draw, encode

from .fit import DEV, HELD, ROOT
from .program import compile_model, edit

METHODS = ("still", "exclusive", "add", "reverse", "size", "tree")


def iou(a, b):
    union = np.count_nonzero(a | b)
    return float(np.count_nonzero(a & b) / union) if union else None


def average(xs):
    values = [x for x in xs if x is not None]
    return float(np.mean(values)) if values else None


def point_target(x, links, matrix):
    poses = matrix[links]
    return np.einsum("nij,nj->ni", poses[:, :3, :3], x) + poses[:, :3, 3]


def appearance(name, model):
    with np.load(ROOT / f"{name}_sensor.npz") as sensor:
        focal = float(sensor["focal"])
        maps = [
            (p, focal, d)
            for p, d in zip(sensor["poses"], sensor["depth"][0], strict=True)
        ]
    points = np.column_stack([model["points"], model["indices"][0]])
    return encode(points, maps), focal


def project(pose, focal):
    cam = camera(pose, focal, 192)
    cam.principal = np.array([64.0, 63.0])
    return cam


def mark(encoding, active):
    # Repaint the selected points pink. Hold camera, support and xyz fixed.
    features = encoding[-1].copy()
    features[active, :2] = [124, 15]
    return (*encoding[:-1], features)


def summaries(rows):
    return {key: average([r[key] for r in rows]) for key in rows[0]}


def evaluate(name, selected=None):
    cv2.setNumThreads(1)
    m = compile_model(name) if selected is None else selected
    prefix = name if selected is None else f"{name}_probe"
    enc, focal = appearance(name, m)
    with np.load(ROOT / f"{name}_eval.npz") as data:
        q = dict(data)
    links = q["links"][tuple(m["indices"])]
    assert np.all(links >= 0)
    actual = q["owners"][:, links]
    dynamic = actual.any(0)
    predicted = m["masks"]
    row = {
        "name": name,
        "parents": m["parent"].tolist(),
        "actual_parents": q["parent"].tolist(),
        "correct": int((m["parent"] == q["parent"]).sum()),
        "points": len(links),
        "active": predicted.sum(1).tolist(),
        "overlap": m["overlap"].round(3).tolist(),
        "codes": m["codes"].tolist(),
        "choice": m["choice"].tolist(),
        "control_iou": [iou(a, b) for a, b in zip(predicted, actual, strict=True)],
        "leakage": float(predicted.any(0)[~dynamic].mean()),
        "actions": q["actions"].tolist(),
    }
    row["methods"] = {}
    row["detail"] = {}
    x = m["points"][:, :3].astype(float)
    for method in METHODS if selected is None else ("tree",):
        views = []
        for a, action in enumerate(q["actions"]):
            target = point_target(x, links, q["transforms"][a])
            xyz = edit(m, action, method)
            err = np.linalg.norm(target - xyz, axis=1)
            for j in range(3 * a, 3 * a + 3):
                cam = project(q["cameras"][j], focal)
                rgb = q["images"][j]
                ref = q["query_links"][j]
                fg = ref >= 0
                image, mask = draw(xyz, enc, cam)
                marks = []
                for i, active in enumerate(predicted):
                    tint, _ = draw(xyz, mark(enc, active), cam)
                    change = (np.abs(image.astype(float) - tint).max(2) >= 32) & mask
                    truth = fg & q["owners"][i, ref.clip(min=0)]
                    marks.append(iou(change, truth))
                    if j == 0 and method == "tree":
                        Image.fromarray(tint).save(ROOT / f"{prefix}_edit{i}.png")
                if j == 0:
                    Image.fromarray(image).save(ROOT / f"{prefix}_{method}.png")
                    Image.fromarray(np.where(fg[:, :, None], rgb, 232)).save(
                        ROOT / f"{prefix}_target.png"
                    )
                views.append(
                    {
                        "moving": float(err[dynamic].mean()),
                        "static": float(err[~dynamic].mean()),
                        "rgb": float(np.abs(image[fg].astype(float) - rgb[fg]).mean()),
                        "silhouette": iou(mask, fg),
                        "edit": average(marks),
                    }
                )
        row["methods"][method] = summaries(views)
        row["detail"][method] = views
    print(
        name, row["parents"], row["actual_parents"], row["methods"]["tree"], flush=True
    )
    return row


def aggregate(rows, baselines=("add", "size", "reverse", "exclusive", "still")):
    means = {
        method: summaries([r["methods"][method] for r in rows])
        for method in (*baselines, "tree")
    }
    bootstrap = np.random.default_rng(23).integers(len(rows), size=(10000, len(rows)))
    comparisons = {}
    for baseline in baselines:
        comparisons[baseline] = {}
        for key in means["tree"]:
            sign = 1 if key in ("edit", "silhouette") else -1
            delta = np.array(
                [
                    sign * (r["methods"]["tree"][key] - r["methods"][baseline][key])
                    for r in rows
                ]
            )
            comparisons[baseline][key] = {
                "gain": float(delta.mean()),
                "wins": int((delta > 0).sum()),
                "interval": np.quantile(
                    delta[bootstrap].mean(1), [0.025, 0.975]
                ).tolist(),
            }
    return {
        "means": means,
        "comparisons": comparisons,
        "correct": sum(r["correct"] for r in rows),
        "total": sum(len(r["parents"]) for r in rows),
        "exact": sum(r["parents"] == r["actual_parents"] for r in rows),
        "leakage": average([r["leakage"] for r in rows]),
        "mask_iou": average([average(r["control_iou"]) for r in rows]),
    }


if __name__ == "__main__":
    names = sys.argv[1:] or DEV + HELD
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(evaluate, names))
    if tuple(names) == DEV + HELD:
        result = aggregate(rows[len(DEV) :])
        print(result["means"], flush=True)
        Path("run/tree_results.json").write_text(
            json.dumps({"held": result, "robots": rows}, indent=2, allow_nan=False)
            + "\n"
        )
