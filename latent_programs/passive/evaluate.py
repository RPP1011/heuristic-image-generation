"""Score future points, click identity and rendered edits, with reference data isolated."""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from joints.draw import encode
from motion.front import draw
from tree.evaluate import average, iou, mark, point_target, project

from .learn import DEV, HELD, ROOT
from .program import METHODS, predict, with_baseline


def clicks(x, links, matrices, test):
    # Group links whose reference transforms agree at every time, ignoring
    # numerical differences between fixed children and their parents.
    history = matrices.transpose(1, 0, 2, 3)
    moved = np.abs(history - np.eye(4)).max((1, 2, 3)) > 1e-4
    seen = set()
    queries = []
    for i in np.flatnonzero(moved):
        if i in seen:
            continue
        equivalent = np.abs(history - history[i]).max((1, 2, 3)) < 1e-4
        seen.update(np.flatnonzero(equivalent))
        valid = np.flatnonzero(test & equivalent[links])
        if len(valid) < 30:
            continue
        pts = x[valid]
        choice = valid[np.linalg.norm(pts - pts.mean(0), axis=1).argmin()]
        queries.append((int(choice), equivalent))
    return queries


def encoding(m, name):
    with np.load(ROOT / f"{name}_rgb.npz") as data:
        rgb = data["rgb"][-1][tuple(m["idx"])]
    with np.load(ROOT / f"{name}_sensor.npz") as data:
        f = float(data["focal"])
        cams = [
            (p, f, d) for p, d in zip(data["poses"], data["depth"][-1], strict=True)
        ]
    return encode(np.column_stack([m["xyz"], rgb, m["idx"][0]]), cams), f


def evaluate(name):
    model = with_baseline(name)
    enc, f = encoding(model, name)
    with np.load(ROOT / f"{name}_eval.npz") as data:
        scene = {
            k: data[k] for k in ("links", "transforms", "images", "cameras", "query")
        }
    links = scene["links"][-1][tuple(model["idx"])]
    assert np.all(links >= 0)
    x = model["xyz"]
    test = np.arange(len(x)) >= len(model["mm"])
    queries = clicks(x, links, scene["transforms"], test)
    row = {
        "name": name,
        "queries": [],
        "samples": int(test.sum()),
        "groups": np.bincount(model["part"]).tolist(),
        "codes": model["part_codes"].tolist(),
        "scores": {},
        "by_horizon": {},
    }
    for click, equivalent in queries:
        row["queries"].append(
            {
                "index": click,
                "sample": x[click].tolist(),
                "links": np.flatnonzero(equivalent).tolist(),
                "predicted_group": int(model["part"][model["neighbor"][click]]),
            }
        )
    for method in METHODS:
        metrics = {
            "all": [],
            "moving": [],
            "rgb": [],
            "silhouette": [],
            "edit": [],
            "group": [],
        }
        by_horizon = []
        tints = []
        if method not in ("still", "flow"):
            labels = model[method][model["neighbor"]]
            for click, equivalent in queries:
                selected = labels == labels[click]
                metrics["group"].append(iou(selected[test], equivalent[links[test]]))
                tints.append((mark(enc, selected), equivalent))
        for h in [1, 2]:
            y = predict(model, h, method)
            truth = point_target(x, links, scene["transforms"][10 + h])
            error = np.linalg.norm(y - truth, axis=1) * 1000.0
            moving = (np.linalg.norm(truth - x, axis=1) >= 0.01) & test
            metrics["all"].extend(error[test])
            metrics["moving"].extend(error[moving])
            by_horizon.append(
                {
                    "h": h,
                    "n": int(moving.sum()),
                    "moving": average(error[moving]),
                    "all": average(error[test]),
                }
            )
            for camera in range(3):
                idx = 3 * h + camera
                pose = project(scene["cameras"][idx], f)
                image, mask = draw(y, enc, pose)
                ref = scene["query"][idx]
                fg = ref >= 0
                rgb = scene["images"][idx]
                metrics["silhouette"].append(iou(mask, fg))
                metrics["rgb"].append(
                    float(np.abs(image[fg].astype(float) - rgb[fg]).mean())
                )
                if h == 2:
                    Image.fromarray(image).save(ROOT / f"{name}_{camera}_{method}.png")
                    if method == "still":
                        Image.fromarray(np.where(fg[:, :, None], rgb, 232)).save(
                            ROOT / f"{name}_{camera}_target.png"
                        )
                for i, (tint, equivalent) in enumerate(tints):
                    altered, _ = draw(y, tint, pose)
                    change = (np.abs(altered.astype(float) - image).max(2) >= 32) & mask
                    metrics["edit"].append(
                        iou(change, fg & equivalent[ref.clip(min=0)])
                    )
                    if h == 2 and method in ("part", "space"):
                        Image.fromarray(altered).save(
                            ROOT / f"{name}_{camera}_{method}_{i}.png"
                        )
        row["scores"][method] = {k: average(v) for k, v in metrics.items()}
        row["by_horizon"][method] = by_horizon
    print(name, len(queries), row["scores"]["part"], flush=True)
    return row


def aggregate(rows):
    means = {
        method: {
            key: average([r["scores"][method][key] for r in rows])
            for key in rows[0]["scores"][method]
        }
        for method in METHODS
    }
    boot = np.random.default_rng(231).integers(len(rows), size=(10000, len(rows)))
    paired = {}
    for method in METHODS[:-1]:
        paired[method] = {}
        for key, value in means[method].items():
            if value is None:
                continue
            direction = 1 if key in ("group", "edit", "silhouette") else -1
            gain = np.array(
                [
                    direction * (r["scores"]["part"][key] - r["scores"][method][key])
                    for r in rows
                ]
            )
            paired[method][key] = {
                "wins": int((gain > 0).sum()),
                "delta": float(gain.mean()),
                "interval": np.quantile(gain[boot].mean(1), [0.025, 0.975]).tolist(),
            }
    return {"mean": means, "paired": paired}


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    cv2.setNumThreads(1)
    with ProcessPoolExecutor(max_workers=3) as workers:
        rows = list(workers.map(evaluate, DEV + HELD))
    summary = aggregate(rows[len(DEV) :])
    print(summary["mean"])
    Path("run/passive_results.json").write_text(
        json.dumps({"held": summary, "robots": rows}, indent=2, allow_nan=False) + "\n"
    )
