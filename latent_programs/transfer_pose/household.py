"""Off-robot transfer of the frozen RGB silhouette estimator to PARIS endpoints."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from joints.data import DEV, FRESH
from joints.draw import transform
from joints.observe import capture
from joints.photo import cameras, project

from . import color

CALIBRATION = slice(0, 4)
READ = slice(4, 10)
CHECK = slice(10, 12)
SIZE = 192
OUT = 128


def calibration(name):
    points, _ = capture(name, "start", CALIBRATION.stop, color=False)
    xyz = points[:, :3]
    with np.load(f"run/joint_{name}_4.npz") as fit:
        digest = hashlib.sha256(
            np.rint(xyz * 10000).astype("<i4").tobytes()
        ).hexdigest()
        if digest != str(fit["digest"]):
            raise ValueError("Calibration point order mismatch")
        mask = np.unpackbits(fit["active"])[: len(xyz)].astype(bool)
        return {
            "points": xyz,
            "masks": mask[None],
            "codes": fit["code"][None],
            "parent": np.array([-1]),
        }


def adapt(image):
    # PARIS projects to continuous raster edges, whereas TinyRenderer samples
    # integer pixels, with y flipped about n-1. Sample the corresponding rays.
    n = len(image)
    x = np.floor(np.arange(SIZE) * n / SIZE).astype(int)
    y = np.minimum(n - 1, np.floor((np.arange(SIZE) + 1) * n / SIZE).astype(int))
    return image[y[:, None], x[None, :], ::-1].copy()


def infer(model, views):
    poses = np.stack([cam[0] for cam, _ in views])
    focal = SIZE * views[0][0][1]
    rgb = np.stack(
        [adapt(cv2.imread(str(path), cv2.IMREAD_COLOR)) for _, path in views]
    )
    result = color.predict(model, np.broadcast_to(rgb, (11, *rgb.shape)), poses, focal)
    assert len(set(map(tuple, result["codes"]))) == 1
    rig = color.rig_subset(model)
    distances = color.silhouettes(rgb)
    costs = [
        float(color.loss(np.array([q]), rig, distances, poses, focal)[0])
        for q in (0, 1)
    ]
    codes = {
        "color": result["codes"][0][0],
        "coarse": result["coarse"][0][0],
        "binary": int(np.argmin(costs)) * 255,
        "rest": 0,
        "middle": 128,
    }
    return {"codes": codes, "endpoint_costs": costs, "trace": result["trace"][0]}


def check_split(partitions):
    centers = [np.array([cam[0][:3, 3] for cam, _ in group]) for group in partitions]
    gap = min(
        np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1).min()
        for i, a in enumerate(centers)
        for b in centers[:i]
    )
    if gap < 1e-6:
        raise ValueError("Repeated camera center between partitions")
    return float(gap)


def estimate(name):
    model = calibration(name)
    splits = [[], [], []]
    predictions = []
    for state in ("start", "end"):
        views = list(cameras(name, state))
        for group, slice_ in zip(splits, (CALIBRATION, READ, CHECK), strict=True):
            group.extend(views[slice_])
        predictions.append(infer(model, views[READ]))
    return model, predictions, check_split(splits)


def score_camera(cam, path, clouds):
    masks = {}
    for key, xyz in clouds.items():
        x, y, _, valid = project(xyz, cam, OUT)
        mask = np.zeros((OUT, OUT), np.uint8)
        mask[y[valid], x[valid]] = 1
        masks[key] = cv2.dilate(mask, np.ones((3, 3), np.uint8)) > 0
    alpha = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)[:, :, 3]
    target = cv2.resize(alpha, (OUT, OUT), interpolation=cv2.INTER_AREA) >= 128
    return {
        key: float((mask & target).sum() / max(1, (mask | target).sum()))
        for key, mask in masks.items()
    }


def average(rows):
    return {
        metric: {
            k: float(np.mean([r[metric][k] for r in rows])) for k in rows[0][metric]
        }
        for metric in ("mae", "accuracy", "iou")
    }


def evaluate(name, model, predictions, gap):
    for endpoint, state in enumerate(("start", "end")):
        row = predictions[endpoint]
        codes = row["codes"]
        row["mae"] = {k: abs(c / 255 - endpoint) for k, c in codes.items()}
        row["accuracy"] = {
            k: int((c >= 128) == bool(endpoint)) for k, c in codes.items()
        }
        clouds = {
            k: transform(model["points"], model["masks"][0], model["codes"][0], c / 255)
            for k, c in codes.items()
        }
        views = list(cameras(name, state))[CHECK]
        row["views"] = [score_camera(cam, path, clouds) for cam, path in views]
        row["iou"] = {k: float(np.mean([v[k] for v in row["views"]])) for k in codes}
    print(name, [r["codes"] for r in predictions], flush=True)
    return {"min_camera_gap": gap, "endpoints": predictions, **average(predictions)}


def main():
    cv2.setNumThreads(1)
    results = {n: estimate(n) for n in DEV + FRESH}
    objects = {n: evaluate(n, *r) for n, r in results.items()}
    summary = {
        key: average([objects[n] for n in names])
        for key, names in [("all", DEV + FRESH), ("held", FRESH), ("dev", DEV)]
    }
    print(summary)
    Path("run/pose_household.json").write_text(
        json.dumps({**summary, "objects": objects}, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
