"""Controlled reconstruction on fresh unseen RGB with synthetic registration error."""

import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from affinity.fit import material
from contours.fit import average
from discovery.hidden import interval
from quality.fit import SIDE, XY, N

from .data import CACHE, ROOT
from .material import surface

NAMES = ["weighted_mean", "previous", "integrated"]


def distort(photo, uid):
    rng = np.random.default_rng([734721, int(uid)])
    views = []
    for _ in range(3):
        shift = rng.uniform(-0.85, 0.85, (1, 1, 2))
        flow = cv2.resize(
            rng.normal(0, 1.15, (8, 8, 2)), (SIDE, SIDE), interpolation=cv2.INTER_CUBIC
        )
        value = cv2.remap(
            photo,
            (XY + shift + flow).astype("f"),
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        lit = (
            value * rng.uniform(0.92, 1.08)
            + rng.normal(0, 4, (1, 1, 3))
            + rng.normal(0, 3.0, photo.shape)
        )
        views.append(lit.clip(0, 255).astype("f"))
    return np.stack(views)


def errors(target, pred):
    return [
        float(abs(a - b).mean(dtype="d"))
        for a, b in [(target, pred)]
        + [(np.diff(target, axis=k), np.diff(pred, axis=k)) for k in (1, 0)]
    ]


def trial(uid):
    cv2.setNumThreads(1)
    image = cv2.imread(str(CACHE / f"{uid}.png"))[:, :, ::-1].copy()
    target = cv2.resize(
        image.astype("f"), (SIDE, SIDE), interpolation=cv2.INTER_CUBIC
    ).clip(0, 255)
    views = distort(target, uid)
    sdf = np.full(views.shape[:3], 9, "f")
    ids = np.ones((N, N), dtype="uint16")
    outputs = [average(views)] + [m(views, sdf, ids)[0] for m in (material, surface)]
    return uid, [errors(target, v) for v in outputs]


def report(rows):
    x = np.array(list(rows.values()))
    improvement = interval(x[:, :-1] - x[:, [-1]])
    return {
        "columns": ["rgb", "dx", "dy"],
        "methods": NAMES,
        "photos": len(x),
        "errors": interval(x),
        "improvement": improvement,
        "pass": all(d[1] > 0 for d in improvement[-1]),
    }


def run():
    with np.load(ROOT / "proposals.npz") as f:
        ids = sorted(set(f["ids"].tolist()))
    results = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for key, vals in pool.map(trial, ids, chunksize=5):
            results[key] = vals
            if len(results) % 400 == 0:
                print(len(results), flush=True)
    out = report(results)
    (ROOT / "recovery-rows.json").write_text(
        json.dumps(results, separators=(",", ":")) + "\n"
    )
    (ROOT / "recovery.json").write_text(json.dumps(out, indent=1) + "\n")
    print(out)


if __name__ == "__main__":
    run()
