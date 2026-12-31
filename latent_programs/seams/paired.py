"""Compare two readouts of the same projected scene on every prompt."""

import hashlib
import json
import zipfile
from concurrent.futures import ProcessPoolExecutor

import cv2

from affinity.edits import png
from discovery.geometry import raster, readout
from discovery.review import tasks
from quality.render import references

from . import aligned, direct


def render(item):
    cv2.setNumThreads(1)
    key, (kind, terms, seed) = item
    prompt = " ".join(terms)
    z = aligned.plan(prompt, seed)
    assert direct.plan(prompt, seed) == {**z, "readout": "rgb8"}
    if kind == "base":
        assert z == aligned.plan(prompt, seed, False)
    pixels = raster(z)
    count = sum(len(g["parts"]) for g in z["groups"])
    return key, count, [png(readout(pixels, mode)) for mode in (None, "rgb8")]


if __name__ == "__main__":
    models = [aligned, direct]
    for module in models:
        module.ROOT.mkdir(exist_ok=True)
        references(module.ROOT, module.plan)
    suite = tasks()
    records = [{}, {}]
    with (
        zipfile.ZipFile(aligned.ROOT / "images.zip", "w") as a,
        zipfile.ZipFile(direct.ROOT / "images.zip", "w") as b,
        ProcessPoolExecutor(max_workers=3) as pool,
    ):
        for k, count, images in pool.map(render, suite.items(), chunksize=2):
            for arc, pixels, manifest in zip([a, b], images, records, strict=True):
                arc.writestr(zipfile.ZipInfo(k + ".png"), pixels)
                manifest[k] = {
                    "sha256": hashlib.sha256(pixels).hexdigest(),
                    "parts": count,
                }
            if len(records[0]) % 100 == 0:
                print(len(records[0]), flush=True)
    for model, meta in zip(models, records, strict=True):
        assert meta.keys() == suite.keys()
        (model.ROOT / "manifest.json").write_text(json.dumps(meta, indent=1) + "\n")
