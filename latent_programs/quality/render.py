"""Render every frozen prompt in opaque ID order. Keep all unsupported requests."""

import hashlib
import io
import json
import zipfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
from PIL import Image

from discovery.geometry import decode
from discovery.review import tasks

from .generate import ROOT, plan


def png(item, planner=plan):
    k, (kind, terms, seed) = item
    cv2.setNumThreads(1)
    prompt = " ".join(terms)
    z = planner(prompt, seed)
    if kind == "base":
        assert z == planner(prompt, seed, lessons=False)
    b = io.BytesIO()
    Image.fromarray(decode(z)).save(b, format="PNG")
    data = b.getvalue()
    return (
        k,
        data,
        hashlib.sha256(data).hexdigest(),
        sum(len(g["parts"]) for g in z["groups"]),
    )


def references(root=ROOT, planner=plan):
    f = json.loads(Path("quality/reference.json").read_text())
    report = []
    for i, r in enumerate(f["prompts"]):
        for seed in f["seeds"]:
            row = {"row": i + 1, "seed": seed}
            try:
                z = planner(r["text"], seed)
            except ValueError as e:
                row["unsupported"] = str(e)
            else:
                path = root / f"ref-{i + 1}-{seed}.png"
                Image.fromarray(decode(z)).save(path)
                row["png"] = str(path)
            report.append(row)
    (root / "reference-results.json").write_text(json.dumps(report, indent=1) + "\n")


def run(root=ROOT, planner=plan):
    references(root, planner)
    manifest = {}
    jobs = tasks()
    with (
        ProcessPoolExecutor(max_workers=3) as pool,
        zipfile.ZipFile(root / "images.zip", "w") as arc,
    ):
        for k, data, digest, count in pool.map(
            partial(png, planner=planner), jobs.items(), chunksize=2
        ):
            manifest[k] = {"sha256": digest, "parts": count}
            arc.writestr(zipfile.ZipInfo(k + ".png"), data)
            if len(manifest) % 50 == 0:
                print(len(manifest), flush=True)
    assert set(manifest) == set(jobs)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")


if __name__ == "__main__":
    run()
