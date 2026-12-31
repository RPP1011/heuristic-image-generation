"""Frozen paired controls. Never select a result conditional on the scores."""

import hashlib
import io
import json
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from discovery.hidden import interval
from discovery.review import tasks

from .collect import DEST, sample
from .data import OUT, sources
from .report import LABELS, features
from .restore import apply


def one(content):
    cv2.setNumThreads(1)
    vals = []
    for mode in range(3):
        old, truth = sample(content, mode)
        new = apply(old)
        vals.append([[cv2.PSNR(truth, pic), *features(pic)] for pic in [old, new]])
    return vals


def reconstruction():
    import pyarrow.parquet as pq

    source = next(Path("cache/knowledge").glob("val-00001-of-00002-*.parquet"))
    with source.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    assert sha == json.loads((OUT / "ceiling.json").read_text())["sha256"]
    excluded = (
        sources()
        | set(np.load(OUT / "validation.npz")["ids"])
        | set(np.load(OUT / "ceiling.npz")["ids"])
    )
    ids = []
    pics = []
    for batch in pq.ParquetFile(source).iter_batches(24, columns=["image_id", "image"]):
        for row in batch.to_pylist():
            uid = str(row["image_id"])
            if uid not in excluded and len(ids) < 120:
                ids.append(uid)
                pics.append(row["image"]["bytes"])
        if len(ids) == 120:
            break
    assert len(set(ids)) == 120
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = np.array(list(pool.map(one, pics)))
    np.savez_compressed(DEST / "reconstruction.npz", ids=ids, values=results)
    return {
        k: describe(results[:, j])
        for j, k in enumerate(["motif192", "motif256", "smooth"])
    }


def describe(x):
    return {
        "before": interval(x[:, 0]),
        "after": interval(x[:, 1]),
        "gain": interval(x[:, 1] - x[:, 0]),
    }


def generation():
    from collections import defaultdict

    by = defaultdict(lambda: defaultdict(list))
    stats = {}
    with (
        zipfile.ZipFile(OUT / "images.zip") as archive,
        zipfile.ZipFile(DEST / "images.zip", "w") as out,
    ):
        for key, (kind, terms, seed) in tasks().items():
            image = np.asarray(Image.open(io.BytesIO(archive.read(key + ".png"))))
            result = apply(image)
            b = io.BytesIO()
            Image.fromarray(result).save(b, format="PNG")
            out.writestr(zipfile.ZipInfo(key + ".png"), b.getvalue())
            stats[key] = [features(image), features(result)]
            by[kind][seed if kind == "pair" else terms[0]].append(stats[key])
    np.savez_compressed(
        DEST / "stats.npz", ids=list(stats), values=list(stats.values())
    )
    return {
        kind: describe(np.stack([np.mean(v, 0) for v in units.values()]))
        for kind, units in by.items()
    }


if __name__ == "__main__":
    cv2.setNumThreads(1)
    report = {
        "fields": LABELS,
        "reconstruction_fields": ["psnr", *LABELS],
        "generation": generation(),
        "reconstruction": reconstruction(),
    }
    (DEST / "results.json").write_text(json.dumps(report, indent=2) + "\n")
