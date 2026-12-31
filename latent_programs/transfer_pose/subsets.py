"""All one-, two- and three-camera subsets of the six-view RGB readout."""

import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from tree.probe import select

from .color import FRESH, HELD, predict


def read(name):
    cv2.setNumThreads(1)
    model = select(name)[0]
    with (
        np.load(FRESH / f"{name}_rgb.npz") as clip,
        np.load(FRESH / f"{name}_sensor.npz") as camera,
    ):
        rgb, poses, f = clip["rgb"], camera["poses"], float(camera["focal"])
    records = []
    for n in (1, 2, 3, 6):
        for ids in itertools.combinations(range(6), n):
            idx = list(ids)
            records.append(
                {
                    "views": idx,
                    "codes": predict(model, rgb[:, idx], poses[idx], f)["codes"],
                }
            )
    return records


def score(rows):
    for name, records in rows.items():
        with np.load(FRESH / f"{name}_eval.npz") as ref:
            q = ref["actions"][:11]
        for r in records:
            r["mae"] = float(np.abs(np.array(r["codes"]) / 255 - q).mean())
    stats = {}
    for n in (1, 2, 3, 6):
        vals = np.array(
            [
                [r["mae"] for r in records if len(r["views"]) == n]
                for records in rows.values()
            ]
        )
        stats[n] = {
            "mean": float(vals.mean()),
            "p90": float(np.quantile(vals, 0.9)),
            "worst": float(vals.max()),
            "per_robot": dict(zip(rows, vals.mean(1).tolist(), strict=True)),
        }
    return stats


def serialize(summary, rows):
    blocks = []
    for name, records in rows.items():
        body = ",\n      ".join(json.dumps(r, allow_nan=False) for r in records)
        blocks.append(f'    "{name}": [\n      {body}\n    ]')
    head = json.dumps(summary, indent=2, allow_nan=False).replace("\n", "\n  ")
    return (
        '{\n  "summary": '
        + head
        + ',\n  "robots": {\n'
        + ",\n".join(blocks)
        + "\n  }\n}\n"
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = dict(zip(HELD, pool.map(read, HELD), strict=True))
    reference = json.loads(Path("run/pose_color_fresh.json").read_text())["robots"]
    assert all(r[-1]["codes"] == reference[k]["codes"] for k, r in rows.items())
    summary = score(rows)
    print(summary)
    Path("run/pose_subsets.json").write_text(serialize(summary, rows))
