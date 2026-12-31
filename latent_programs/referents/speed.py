"""Alternate original and batched paths and verify every released image."""

import io
import json
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image

from affinity.generate import translate
from discovery import geometry
from discovery.hidden import interval
from discovery.review import tasks

from . import fixed, generate


def check_batch(job, is_fixed):
    module = fixed if is_fixed else generate
    cv2.setNumThreads(1)
    edits = json.loads((module.ROOT / "edits.json").read_text())
    with (
        ZipFile(module.ROOT / "images.zip") as original,
        ZipFile(module.ROOT / "edited.zip") as moved,
    ):
        results = {}
        for key, (_, terms, seed) in job:
            z = module.plan(" ".join(terms), seed)
            changed = translate(z, 1, edits[key]["index"], 8, -6)
            timings = []
            n = int(key[1:])
            for j, (scene, arc) in enumerate([(z, original), (changed, moved)]):
                stages = {}
                rasters = {}
                order = [0, 1] if (n + j) % 2 == 0 else [1, 0]
                for fast in order if n < 48 else [1]:
                    t = time.process_time_ns()
                    rasters[fast] = geometry.raster(scene, batch=bool(fast))
                    stages[fast] = time.process_time_ns() - t
                if n < 48:
                    np.testing.assert_array_equal(rasters[0], rasters[1], err_msg=key)
                    timings.append([stages[0], stages[1]])
                decoded = geometry.readout(rasters[1], scene.get("readout"))
                np.testing.assert_array_equal(
                    decoded,
                    np.array(Image.open(io.BytesIO(arc.read(key + ".png")))),
                    err_msg=key,
                )
            results[key] = timings
        return results


def run(module):
    suite = list(tasks().items())
    rows = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for batch in pool.map(
            partial(check_batch, is_fixed=module is fixed),
            [suite[i : i + 12] for i in range(0, len(suite), 12)],
        ):
            rows.update(batch)
            if len(rows) % 120 == 0:
                print(module.ROOT, len(rows), flush=True)
    assert len(rows) == 520
    sample = {k: v for k, v in rows.items() if v}
    assert len(sample) == 48
    secs = np.array(list(sample.values()), float).sum(1) / 1e9
    assert secs[:, 1].sum() < secs[:, 0].sum()
    result = {
        "decoded_equal": 2 * len(rows),
        "raster_equal": 2 * len(sample),
        "columns": ["original", "batched"],
        "seconds": secs.sum(0).tolist(),
        "total_ratio": float(secs[:, 0].sum() / secs[:, 1].sum()),
        "paired_seconds_per_scene_and_edit": interval(secs[:, 0] - secs[:, 1]),
        "timings_ns": sample,
    }
    print(module.ROOT, result["seconds"], result["total_ratio"], flush=True)
    (module.ROOT / "throughput.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    for model in (fixed, generate):
        run(model)
