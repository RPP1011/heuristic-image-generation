"""Fit local head verification and relative extent checks from visual reviews."""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import cv2 as cv
import numpy as np

from . import gait_shape as gs
from .catalog import ROOT
from .measure_near import rules
from .near_shape import evaluate
from .observe import read_image
from .profile_shape import HERE


def observations(item):
    uid, rows = item
    g = gs.luminance(read_image(ROOT / f"cache/contours/{uid}.jpg"))
    candidates = gs.scan(g, minimum=1.95)
    indices, targets = [], []
    for x, y, d, review in rows:
        if review == "?":
            continue
        matches = np.where(np.max(abs(candidates[:, 1:4] - [x, y, d]), axis=1) < 0.001)[
            0
        ]
        if len(matches) != 1:
            raise ValueError(f"Changed search for {uid}, {(x, y, d)}")
        indices.append(matches[0])
        targets.append(review or [0, 0, 0])
    if not indices:
        return []
    return list(zip(gs.describe(g, candidates[indices]), targets, strict=True))


def regress(x, y):
    from sklearn.ensemble import HistGradientBoostingRegressor

    model = HistGradientBoostingRegressor(
        max_iter=65,
        learning_rate=0.085,
        max_leaf_nodes=5,
        min_samples_leaf=14,
        l2_regularization=4,
        max_bins=48,
        early_stopping=False,
        random_state=318,
    ).fit(x, y)
    forest = []
    for (estimator,) in model._predictors:
        tree = []
        for node in estimator.nodes:
            if node["is_leaf"]:
                tree.append(round(float(node["value"]), 7))
            else:
                tree.append(
                    [
                        int(node["feature_idx"]),
                        float(node["num_threshold"]),
                        int(node["left"]),
                        int(node["right"]),
                    ]
                )
        forest.append(tree)
    return {"intercept": float(model._baseline_prediction.item()), "checks": forest}


def fit(x, y):
    present = y[:, 0] > 0
    model = rules([(v, 1 if ok else -1, 1.0) for v, ok in zip(x, present, strict=True)])
    model["extent"] = [regress(x[present], target) for target in y[present].T]
    return model


def validation(x, y, batches):
    pred = np.zeros((len(y), 4))
    for batch in sorted(set(batches)):
        test = batches == batch
        model = fit(x[~test], y[~test])
        for k, check in enumerate([model, *model["extent"]]):
            pred[test, k] = evaluate(x[test], check)
    yes = y[:, 0] > 0
    print(
        "held-out absolute errors (bottom,width,shift)",
        abs(y[yes] - pred[yes, 1:]).mean(0),
    )
    print("fixed extent errors", abs(y[yes] - [6.35, 2.32, 0]).mean(0))
    for threshold in [-0.5, 0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4]:
        keep = (pred[:, 0] >= threshold) & (x[:, 0] >= gs.MINIMUM)
        print(
            threshold,
            keep.sum(),
            (keep & yes).sum(),
            round((keep & yes).sum() / max(1, keep.sum()), 3),
        )
    return pred


def export(model):
    """Only export the extent checks needed to draw the selected outline."""
    height, _, shift = model["extent"]
    return {
        **{k: v for k, v in model.items() if k != "extent"},
        "height": height,
        "shift": shift,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    reviews = json.loads((HERE / "gait_marks.json").read_text())
    data = []
    with Pool(args.jobs) as pool:
        for batch, group in enumerate(reviews):
            for result in pool.imap(
                observations,
                sorted(group.items(), key=lambda item: int(item[0])),
                chunksize=5,
            ):
                data.extend((features, target, batch) for features, target in result)
    x, y, batches = map(np.asarray, zip(*data, strict=True))
    if args.validate:
        validation(x, y, batches)
    args.output.write_text(json.dumps(export(fit(x, y)), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
