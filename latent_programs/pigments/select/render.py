"""Measure color-selective changes on every frozen prompt."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from zipfile import ZipFile, ZipInfo

from distinctive.data import ROOT as BEFORE
from pigments.data import ROOT as ORIGINAL
from pigments.render import render

from .generate import ROOT, plan


def run():
    jobs = json.loads((ORIGINAL / "suite.json").read_bytes())
    manifest = {}
    with (
        ProcessPoolExecutor(max_workers=3) as pool,
        ZipFile(BEFORE / "images.zip") as source,
        ZipFile(ROOT / "images.zip", "w") as target,
    ):
        inputs = [(k, t, source.read(t[2] + ".png")) for k, t in jobs.items()]
        for i, (key, image, row) in enumerate(
            pool.map(partial(render, planner=plan), inputs, chunksize=4), 1
        ):
            target.writestr(ZipInfo(key + ".png"), image)
            manifest[key] = row
            if i % 80 == 0:
                print("Selective", i, flush=True)
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")


if __name__ == "__main__":
    run()
