"""Score unseen images, silhouette and localized recolors."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from joints.data import DEV, FRESH
from joints.draw import camera, draw, encode, transform
from joints.observe import capture
from joints.photo import buffer, cameras
from joints.score import surface
from motion.front import draw as front
from motion.view3d import metrics
from tree.evaluate import iou, mark, summaries

from .surface import render

ROOT = Path("cache/stills")


def scene(name, n=12):
    import hashlib

    pts, maps = capture(name, "start", n, color=True)
    with np.load(f"run/joint_{name}_{n}.npz") as fit:
        assert hashlib.sha256(
            np.rint(pts[:, :3] * 10000).astype("<i4").tobytes()
        ).hexdigest() == str(fit["digest"])
        mask = np.unpackbits(fit["active"])[: len(pts)].astype(bool)
        code = fit["code"]
    return pts[:, :3], encode(pts, maps), mask, code


def score(ref, fg, actual, image, mask, edited):
    delta = np.abs(edited.astype(float) - image).max(2) >= 32
    return {
        "rgb": float(np.abs(image.astype(float) - ref)[fg].mean()),
        "iou": iou(mask, fg),
        "edit": iou(delta, actual),
        "missed": int((fg & ~mask).sum()),
        "spill": int((~actual & delta).sum()),
        "excess": int((mask & ~fg).sum()),
        "area_mae": float(
            np.abs(image.astype(float) - ref).sum() / max(1, 3 * fg.sum())
        ),
        "ssim": metrics(ref, image)["ssim"],
    }


def evaluate(name):
    cv2.setNumThreads(1)
    pts, enc, active, code = scene(name)
    xyz = transform(pts, active, code)
    cams = list(cameras(name, "end", "test"))
    outputs = []
    for (p, f), _ in cams:
        cam = camera(p, f, 1)
        out = {}
        for key in ("old", "front", "narrow", "wide", "ungated", "surface"):

            def decode(encoding, key=key, cam=cam):
                if key in ("old", "front"):
                    return (draw if key == "old" else front)(xyz, encoding, cam)
                return render(xyz, encoding, cam, active, mode=key)

            im, mask = decode(enc)
            tint, other = decode(mark(enc, active))
            assert np.array_equal(mask, other)
            out[key] = (im, mask, tint)
        outputs.append(out)
    dyn = surface(name, "end", "dynamic")
    sta = surface(name, "start", "static")
    rows = []
    for i, ((cam, path), out) in enumerate(zip(cams, outputs, strict=True)):
        raw = cv2.resize(
            cv2.imread(str(path), -1), (128, 128), interpolation=cv2.INTER_AREA
        )
        ref = raw[:, :, 2::-1].copy()
        fg = raw[:, :, 3] >= 128
        ref[~fg] = 232
        actual = (buffer(dyn, cam, 128) < buffer(sta, cam, 128)) & fg
        rows.append({k: score(ref, fg, actual, *v) for k, v in out.items()})
        np.savez_compressed(
            ROOT / f"{name}_{i}.npz",
            ref=ref,
            truth=actual,
            **{k: v[0] for k, v in out.items()},
            tint=out["surface"][2],
        )
    means = {k: summaries([r[k] for r in rows]) for k in rows[0]}
    print(
        name,
        [
            (
                k,
                round(v["rgb"], 2),
                round(v["iou"], 3),
                round(v["edit"], 3),
                round(v["area_mae"], 2),
            )
            for k, v in means.items()
        ],
        flush=True,
    )
    return {"name": name, "scores": means, "views": rows}


def summarize(rows):
    methods = rows[0]["scores"].keys()
    means = {m: summaries([r["scores"][m] for r in rows]) for m in methods}
    idx = np.random.default_rng(781).integers(len(rows), size=(10000, len(rows)))
    gains = {}
    for m in methods:
        gains[m] = {}
        for k in means[m]:
            diff = np.array(
                [r["scores"]["surface"][k] - r["scores"][m][k] for r in rows]
            ) * (1 if k in ("iou", "edit", "ssim") else -1)
            gains[m][k] = {
                "gain": float(diff.mean()),
                "wins": int((diff > 0).sum()),
                "interval": np.quantile(diff[idx].mean(1), [0.025, 0.975]).tolist(),
            }
    return {"means": means, "gains": gains, "objects": rows}


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    confirm = "--confirm" in sys.argv
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(evaluate, DEV + (FRESH if confirm else ())))
    out = {"dev": summarize(rows[:2])}
    if confirm:
        out["test"] = summarize(rows[2:])
    path = Path("run/stills_surface.json") if confirm else ROOT / "dev.json"
    path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
