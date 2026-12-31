"""Fixed optical flow forecasts from anonymous RGB clips, without calibration."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

from tree.fit import DEV, HELD

ROOT = Path("cache/passive")
HORIZONS = (1, 2)
METHODS = ("still", "phase", "farneback", "dis", "dis_two", "dis_accel")


def extrapolate(last, pair, horizon):
    """Forward displacements at current pixel coordinates over 1 and 2 past steps."""
    h = horizon
    acceleration = 2 * last - pair
    return {
        "dis": h * last,
        "dis_two": (h / 2) * pair,
        "dis_accel": h * last + 0.5 * (h * (h + 1) / 2) * acceleration,
    }


def forecast(clip):
    """Input RGB [time,view,y,x,channel]. Output dx,dy [horizon,view,y,x,2]."""
    if (
        clip.ndim != 5
        or clip.shape[0] != 11
        or clip.shape[-1] != 3
        or clip.dtype != np.uint8
    ):
        raise ValueError("Need exactly 11 observed uint8 RGB frames per camera")
    _, views, height, width, _ = clip.shape
    shape = (len(HORIZONS), views, height, width, 2)
    output = {method: np.zeros(shape, np.float32) for method in METHODS}
    for v in range(views):
        past, previous, current = [
            cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in clip[-3:, v]
        ]

        # Backward warps are indexed by the pixels we need to forecast.
        def dis(source, target):
            engine = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
            return -engine.calc(source, target, None)

        last, pair = dis(current, previous), dis(current, past)
        farneback = -cv2.calcOpticalFlowFarneback(
            current, previous, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )
        phase = (0.0, 0.0)
        if not np.array_equal(previous, current):
            phase, _ = cv2.phaseCorrelate(
                previous.astype(np.float32), current.astype(np.float32)
            )
        for i, h in enumerate(HORIZONS):
            output["phase"][i, v] = np.asarray(phase) * h
            output["farneback"][i, v] = farneback * h
            for key, value in extrapolate(last, pair, h).items():
                output[key][i, v] = value
    return output


def targets(depth, links, pose, focal, transforms):
    """Evaluator only. Project frame-10 samples, including future occlusions."""
    height, width = depth.shape
    y, x = np.nonzero((depth > 0) & (links >= 0))
    z = depth[y, x] / 1000
    local = (
        np.column_stack(
            [(x - width / 2) / focal, (height / 2 - 1 - y) / focal, -np.ones_like(z)]
        )
        * z[:, None]
    )
    world = local @ pose[:3, :3].T + pose[:3, 3]
    mats = transforms[links[y, x]]
    future = np.einsum("nij,nj->ni", mats[:, :3, :3], world) + mats[:, :3, 3]
    # Invert the stored camera basis to avoid round-trip error in static pixels.
    camera = local + (future - world) @ np.linalg.inv(pose[:3, :3].astype(float)).T
    if not np.all(camera[:, 2] < 0):
        raise ValueError("Future samples behind camera")
    uv = camera[:, :2] * [focal, -focal] / -camera[:, 2, None] + [
        width / 2,
        height / 2 - 1,
    ]
    truth = uv - np.column_stack([x, y])
    groups = {
        "foreground": np.ones(len(y), bool),
        "moving_mm": np.linalg.norm(future - world, axis=1) >= 0.010,
        "moving_px": np.linalg.norm(truth, axis=1) >= 1,
        "stationary": np.linalg.norm(future - world, axis=1) < 1e-6,
    }
    return (y, x), truth, groups


def means(rows):
    if not rows:
        return None
    return {k: float(np.mean([row[k] for row in rows])) for k in METHODS}


def score(name, predicted):
    with np.load(ROOT / f"{name}_eval.npz") as ref:
        depth, links = ref["depth"][10], ref["links"][10]
        poses, focal = ref["poses"], float(ref["focal"])
        transforms = ref["transforms"]
    horizons = {}
    for i, h in enumerate(HORIZONS):
        views = []
        for v, pose in enumerate(poses):
            (y, x), truth, groups = targets(
                depth[v], links[v], pose, focal, transforms[10 + h]
            )
            errors = {
                k: np.linalg.norm(p[i, v, y, x] - truth, axis=1)
                for k, p in predicted.items()
            }
            views.append(
                {
                    "count": {g: int(mask.sum()) for g, mask in groups.items()},
                    "epe": {
                        g: {k: float(e[mask].mean()) for k, e in errors.items()}
                        if mask.any()
                        else None
                        for g, mask in groups.items()
                    },
                }
            )
        avg = {
            g: means([row["epe"][g] for row in views if row["count"][g]])
            for g in groups
        }
        horizons[str(h)] = {"means": avg, "views": views}
    average = {
        g: means(
            [
                row["means"][g]
                for row in horizons.values()
                if row["means"][g] is not None
            ]
        )
        for g in groups
    }
    return {"name": name, "means": average, "horizons": horizons}


def run(name):
    with np.load(ROOT / f"{name}_rgb.npz") as data:
        predicted = forecast(data["rgb"])
    if any(not np.isfinite(flow).all() for flow in predicted.values()):
        raise ValueError("Nonfinite flow")
    robot = score(name, predicted)
    print(name, "moving_mm", robot["means"]["moving_mm"], flush=True)
    return robot


def pool_motion(robot):
    """Sensitivity only. Weight cameras and horizons by eligible pixel count."""
    rows = [
        v
        for horizon in robot["horizons"].values()
        for v in horizon["views"]
        if v["count"]["moving_mm"]
    ]
    return {
        key: float(
            np.average(
                [v["epe"]["moving_mm"][key] for v in rows],
                weights=[v["count"]["moving_mm"] for v in rows],
            )
        )
        for key in METHODS
    }


def summary(robots):
    groups = robots[0]["means"]
    avg = {
        g: means([r["means"][g] for r in robots if r["means"][g] is not None])
        for g in groups
    }
    per_horizon = {
        str(h): {
            g: means(
                [
                    r["horizons"][str(h)]["means"][g]
                    for r in robots
                    if r["horizons"][str(h)]["means"][g] is not None
                ]
            )
            for g in groups
        }
        for h in HORIZONS
    }
    rng = np.random.default_rng(34)
    idx = rng.integers(len(robots), size=(10000, len(robots)))
    diff = {}
    for key in METHODS:
        if key == "dis":
            continue
        m = [r["means"]["moving_mm"] for r in robots]
        delta = np.array([r[key] - r["dis"] for r in m])
        diff[key] = {
            "delta_px": float(delta.mean()),
            "dis_wins": int((delta > 0).sum()),
            "paired_95": np.percentile(delta[idx].mean(axis=1), [2.5, 97.5]).tolist(),
        }
    return {
        "means": avg,
        "by_horizon": per_horizon,
        "sensitivity_pooled_moving_mm": means([pool_motion(r) for r in robots]),
        "control_minus_dis_moving_mm": diff,
        "robots": robots,
    }


def main():
    cv2.setNumThreads(1)
    results = {"opencv": cv2.__version__, "dev": summary([run(n) for n in DEV])}
    print("dev", results["dev"]["means"])
    if "--dev" in sys.argv:
        return
    results["held"] = summary([run(n) for n in HELD])
    print("held", results["held"]["means"])
    Path("run").mkdir(exist_ok=True)
    Path("run/passive_rgb.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
