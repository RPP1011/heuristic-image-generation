"""Measure interpolation only after retaining all four counterfactual fields."""

import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from constellations.evaluate_fill import annotations
from transport.features import GRID, SIDE
from transport.score import errors

from .data import ROOT
from .gaps import ALL
from .predict import PREVIOUS, SCALE, clip_tasks
from .score import appearance, fields, pair, report, rgb, write


def magnitude(d, mirror):
    moves = d[:, [7, 8, 9]].copy()
    moves[mirror, :, :, :, 0] = (SIDE - 1 - 2 * GRID[:, 0]).reshape(16, 16) - moves[
        mirror, :, :, :, 0
    ]
    size = np.linalg.norm(moves, axis=-1).transpose(0, 2, 1, 3)
    hidden = np.arange(16)[None, :] // 4 == np.arange(len(d))[:, None] % 4
    return {
        label: size[mask].mean((0, 2)).tolist()
        for label, mask in [("hidden", hidden), ("visible", ~hidden)]
    }


def run():
    cv2.setNumThreads(1)
    summary = {}
    for name in ["clips", "spair"]:
        with (
            np.load(ROOT / (name + "-gaps.npz")) as f,
            np.load(ROOT / (name + ".npz")) as old,
        ):
            flow = f["delta"].astype("f") / SCALE
            baseline = fields() if name == "spair" else old["delta"].astype("f") / SCALE
            summary[name] = magnitude(baseline, old["mirror"])
            assert (
                np.where(f["weak"][:, None, :, :, None], 0, flow - baseline[:, [-1]])
                == 0
            ).all()
        if name == "clips":
            rows = [
                appearance(np.load(a), np.load(b), d, i)
                for (_, i, a, b), d in zip(clip_tasks(), flow, strict=True)
            ]
            key = "clip"
        else:
            key = name
            jobs = json.loads((PREVIOUS / "held.json").read_bytes())["pairs"]
            with ProcessPoolExecutor(2) as pool:
                rows = list(
                    pool.map(
                        pair,
                        [
                            (i, p, d)
                            for i, (p, d) in enumerate(zip(jobs, flow, strict=True))
                        ],
                        chunksize=8,
                    )
                )
        with np.load(ROOT / (key + "-rgb.npz")) as f:
            combined = np.concatenate([f["values"], rows], axis=1)
            np.savez_compressed(
                ROOT / (key + "-gap-rgb.npz"), units=f["units"], values=combined
            )
            out = rgb(f["units"].tolist(), combined, ALL)
        write(key + "-gap-rgb", out)
        print(
            key, np.round(np.array(out["means"])[-5:, :, 0], 5), out["pass"], flush=True
        )
    write("magnitude", summary)
    with np.load(ROOT / "landmarks.npz") as f:
        records = dict(f)
    dist = []
    for (name, row), expected, d in zip(
        annotations(), records["names"], flow, strict=True
    ):
        assert name == expected
        dist.append(errors(row, d))
    records["distance"] = np.concatenate(
        [records["distance"], np.concatenate(dist, axis=1)]
    )
    np.savez_compressed(ROOT / "gap-landmarks.npz", **records)
    scores = report(**records, methods=ALL)
    write("gap-landmarks", scores)
    for k in ["hidden", "visible"]:
        print(k, np.round(np.array(scores[k]["mean"])[-5:, 1, 0], 5), flush=True)
    print(scores["recovery"], scores["retention"])


if __name__ == "__main__":
    run()
