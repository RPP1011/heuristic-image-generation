"""Score targeted resampling at fixed part IDs, geometry code and point count."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree

from . import connected
from .bench import cohort, shape
from .coherence import metrics
from .fetch import ROOT
from .local import FILE, Local
from .local_study import compare
from .partition import partition
from .range_program import decode, encode
from .range_study import halves, overlap, rendered
from .rotate_data import shell

REPORT = Path("run/assembly_resample.json")


def evaluate(case):
    i, p = case
    with np.load(FILE) as w:
        model = Local(w)
    first, second = halves(i)
    raw, _ = encode(model, shell(p[first]))
    xyz, ids = decode(model, raw)
    clouds = {"original": xyz}
    for key in ("isolated", "contact"):
        generated, groups = connected.decode(model, raw, contact=key == "contact")
        assert np.array_equal(ids, groups)
        clouds[key] = generated
    with h5py.File(ROOT / "test0.h5") as f:
        labels = f["seg"][i][second]
    ref = p[second]
    truth = labels == np.bincount(labels).argmax()
    samples = ref[truth]
    query = samples[np.linalg.norm(samples - samples.mean(0), axis=1).argmin()]
    groups = partition(xyz)
    band = int(groups[cKDTree(xyz).query(query)[1]])
    a, b = rendered(ref, truth)
    scores = {}
    for name, points in clouds.items():
        fg, paint = rendered(points, groups == band)
        scores[name] = {
            **metrics(points, fg),
            **shape(ref, points),
            "iou": float(np.mean(overlap(a, fg))),
            "paint": float(np.mean(overlap(b, paint))),
            "changed": int((points != xyz).any(1).sum()),
        }
    return {"id": i, "hex": raw.hex(), "band": band, "scores": scores}


def main():
    subjects = cohort("test", 1280)[1152:]
    assert len(subjects) == 128
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(evaluate, subjects))
    report = {}
    for key in rows[0]["scores"]["original"]:
        report[key] = compare(
            {k: [r["scores"][k][key] for r in rows] for k in rows[0]["scores"]},
            "contact",
        )
        print(key, {k: round(v["mean"], 5) for k, v in report[key].items()})
    REPORT.write_text(
        json.dumps({"summary": report, "cases": rows}, indent=1, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
