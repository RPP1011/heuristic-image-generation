"""Read calibrated hierarchy amplitudes from registered RGB silhouettes."""

import argparse
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize

from tree.fit import DEV, HELD
from tree.probe import select

from .read import Decoder, quantize

OLD = Path("cache/passive")
FRESH = Path("cache/transfer_pose")
PIXEL_SCALE = 3.0


def silhouettes(rgb):
    """Estimate studio background independently in each image."""
    out = []
    for im in rgb:
        edge = np.concatenate([im[0], im[-1], im[:, 0], im[:, -1]])
        bg = np.median(edge, axis=0).astype(np.int16)
        fg = np.abs(im.astype(np.int16) - bg).max(-1) > 2
        out.append(cv2.distanceTransform((~fg).astype(np.uint8), cv2.DIST_L2, 5))
    return np.stack(out)


def rig_subset(model, budget=1536, mode="tree"):
    moving = np.flatnonzero(model["masks"].any(axis=0))
    if not len(moving):
        raise ValueError("No active calibration samples")
    idx = np.random.default_rng(381).permutation(moving)[:budget]
    return Decoder(
        {
            "points": model["points"][idx],
            "masks": model["masks"][:, idx],
            "parent": model["parent"],
            "codes": model["codes"],
        },
        mode=mode,
        limit=0,
    )


def project(xyz, poses, focal, size):
    local = (xyz - poses[:, None, :3, 3]) @ poses[:, :3, :3]
    z = -local[:, :, 2]
    uv = local[:, :, :2] * [focal, -focal] / z[:, :, None] + [size / 2, size / 2 - 1]
    return uv, local


def sample(field, uv):
    """Bilinear distance and image-space derivative at each projected sample."""
    v, h, w = field.shape
    x, y = uv.transpose(2, 0, 1)
    x = x.clip(0, w - 1.00001)
    y = y.clip(0, h - 1.00001)
    i, j = x.astype(int), y.astype(int)
    a, b = x - i, y - j
    view = np.arange(v)[:, None]
    p, q = field[view, j, i], field[view, j, i + 1]
    r, s = field[view, j + 1, i], field[view, j + 1, i + 1]
    dx = (q - p) * (1 - b) + (s - r) * b
    dy = (r - p) * (1 - a) + (s - q) * a
    distance = p * (1 - b) + r * b + dx * a
    return distance, dx * (uv[:, :, 0] == x), dy * (uv[:, :, 1] == y)


def loss(action, rig, field, poses, focal):
    xyz, jac = rig.forward(action, True)
    uv, local = project(xyz, poses, focal, field.shape[-1])
    d, dx, dy = sample(field, uv)
    hyp = np.hypot(d, PIXEL_SCALE)
    value = (hyp - PIXEL_SCALE).mean()
    weight = d / hyp / d.size
    x, y, z = local.transpose(2, 0, 1)
    gx = -weight * focal * dx / z
    gy = weight * focal * dy / z
    gz = -(gx * x + gy * y) / z
    local_grad = np.stack([gx, gy, gz], axis=-1)
    world_grad = (local_grad @ poses[:, :3, :3].transpose(0, 2, 1)).sum(axis=0)
    return value, np.einsum("np,nkp->k", world_grad, jac)


def initialize(rig, fields, poses, focal):
    """Fixed amplitude grid. Share only the projection table across times."""
    candidates = np.array(
        list(itertools.product(np.linspace(0, 1, 4), repeat=len(rig.axes)))
    )
    table = np.empty((len(candidates), len(fields)))
    size = fields.shape[-1]
    for i, action in enumerate(candidates):
        xyz = rig.forward(action)
        uv, _ = project(xyz[:512], poses, focal, size)
        x, y = np.rint(uv).astype(int).clip(0, size - 1).transpose(2, 0, 1)
        d = fields[:, np.arange(len(poses))[:, None], y, x]
        table[i] = np.hypot(d, PIXEL_SCALE).mean(axis=(1, 2))
    return candidates[table.argmin(axis=0)]


def predict(model, rgb, poses, focal, mode="tree"):
    if len(rgb) != 11:
        raise ValueError("Require the 11 observed frames")
    fields = np.stack([silhouettes(views) for views in rgb])
    rig = rig_subset(model, mode=mode)
    initial = initialize(rig, fields, poses, focal)
    actions = []
    trace = []
    for field, start in zip(fields, initial, strict=True):
        result = minimize(
            loss,
            start,
            args=(rig, field, poses, focal),
            method="L-BFGS-B",
            bounds=[(0, 1)] * len(rig.axes),
            jac=True,
            options={"maxiter": 25, "ftol": 1e-8},
        )
        actions.append(result.x)
        trace.append(
            {
                "iterations": int(result.nit),
                "converged": bool(result.success),
                "loss": float(result.fun),
            }
        )
    return {
        "codes": quantize(np.stack(actions)).tolist(),
        "coarse": quantize(initial).tolist(),
        "trace": trace,
    }


def read(name, root, mode="tree"):
    model = select(name)[0]
    with (
        np.load(root / f"{name}_rgb.npz") as clip,
        np.load(root / f"{name}_sensor.npz") as cameras,
    ):
        return predict(
            model, clip["rgb"], cameras["poses"], float(cameras["focal"]), mode=mode
        )


def evaluate(name, record, root):
    codes = np.array(record["codes"])
    with np.load(root / f"{name}_eval.npz") as ref:
        actions = ref["actions"][:11]
    estimates = {
        "color": codes / 255,
        "coarse": np.array(record["coarse"]) / 255,
        "midpoint": 128 / 255,
        "first": codes[0] / 255,
    }
    errors = {key: np.abs(value - actions) for key, value in estimates.items()}
    mae = {key: float(e.mean()) for key, e in errors.items()}
    print(name, mae, flush=True)
    return {
        **record,
        "mae": mae,
        "control_mae": errors["color"].mean(axis=0).tolist(),
        "frame_mae": errors["color"].mean(axis=1).tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument(
        "--add", action="store_true", help="Run additive control on the fresh cohort"
    )
    args = parser.parse_args()
    root = FRESH if args.fresh or args.add else OLD
    mode = "add" if args.add else "tree"
    cv2.setNumThreads(1)
    names = DEV if args.dev else DEV + HELD
    predictions = {name: read(name, root, mode=mode) for name in names}
    robots = {
        name: evaluate(name, record, root) for name, record in predictions.items()
    }
    if args.dev:
        return
    summary = {
        g: {
            k: float(np.mean([robots[n]["mae"][k] for n in group]))
            for k in robots[names[0]]["mae"]
        }
        for g, group in [("dev", DEV), ("held", HELD)]
    }
    rng = np.random.default_rng(191)
    idx = rng.integers(len(HELD), size=(10000, len(HELD)))
    paired = {}
    for control in ("coarse", "midpoint", "first"):
        diff = np.array(
            [robots[n]["mae"][control] - robots[n]["mae"]["color"] for n in HELD]
        )
        paired[control] = {
            "reduction": float(diff.mean()),
            "wins": int((diff > 0).sum()),
            "paired_95": np.percentile(diff[idx].mean(axis=1), [2.5, 97.5]).tolist(),
        }
    summary["held_differences"] = paired
    print(summary)
    path = Path("run/pose_color_fresh.json" if args.fresh else "run/pose_color.json")
    if args.add:
        path = Path("run/pose_color_add.json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(
        json.dumps({"robots": robots, **summary}, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
