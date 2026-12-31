"""Test control nesting from registered RGB changes without calibration or depth."""

import json
from pathlib import Path

import numpy as np

from .fit import DEV, HELD, ROOT, forest


def changes(views, mode):
    rgb = views.astype(np.int16)
    border = np.concatenate(
        [rgb[:, :, 0], rgb[:, :, -1], rgb[:, :, :, 0], rgb[:, :, :, -1]], axis=2
    )
    bg = np.median(border, axis=2)[:, :, None, None, :]
    fg = np.abs(rgb - bg).max(-1) > 2
    if mode == "departure":
        return fg[0] & ~fg[1:]
    if mode == "change":
        return fg[0] & (np.abs(rgb[1:] - rgb[0]).max(-1) > 16)
    raise ValueError(mode)


def predict(views, mode):
    flags = changes(views, mode)
    return forest(flags.reshape(len(flags), -1))[0]


def check(name):
    with np.load(ROOT / f"{name}_rgb.npz") as data:
        views = data["views"]
    results = {}
    for mode in ("departure", "change"):
        for n in (1, 2, 4, 8):
            results[f"{mode}_{n}"] = predict(views[:, :n], mode).tolist()
    with np.load(ROOT / f"{name}_eval.npz") as ref:
        parent = ref["parent"].tolist()
    return {"name": name, "truth": parent, "predictions": results}


if __name__ == "__main__":
    rows = [check(name) for name in DEV + HELD]
    held = rows[len(DEV) :]
    scores = {}
    for key in held[0]["predictions"]:
        scores[key] = {
            "exact": sum(r["predictions"][key] == r["truth"] for r in held),
            "correct": sum(
                int((np.array(r["predictions"][key]) == r["truth"]).sum()) for r in held
            ),
        }
    print(scores)
    Path("run/tree_rgb.json").write_text(
        json.dumps({"held": scores, "robots": rows}, indent=2) + "\n"
    )
