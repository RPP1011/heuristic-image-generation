"""Render every frozen prompt in opaque ID order. Keep all unsupported requests."""

import hashlib
import io
import json
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
from PIL import Image

from discovery.geometry import decode
from discovery.review import tasks

from .generate import ROOT, plan


def png(item):
    k, (kind, terms, seed) = item
    cv2.setNumThreads(1)
    prompt = " ".join(terms)
    z = plan(prompt, seed)
    if kind == "base":
        assert z == plan(prompt, seed, lessons=False)
    b = io.BytesIO()
    Image.fromarray(decode(z)).save(b, format="PNG")
    data = b.getvalue()
    return (
        k,
        data,
        hashlib.sha256(data).hexdigest(),
        sum(len(g["parts"]) for g in z["groups"]),
    )


def references():
    f = json.loads(Path("quality/reference.json").read_text())
    report = []
    for i, r in enumerate(f["prompts"]):
        for seed in f["seeds"]:
            row = {"row": i + 1, "seed": seed}
            try:
                z = plan(r["text"], seed)
            except ValueError as e:
                row["unsupported"] = str(e)
            else:
                path = ROOT / f"ref-{i + 1}-{seed}.png"
                Image.fromarray(decode(z)).save(path)
                row["png"] = str(path)
            report.append(row)
    (ROOT / "reference-results.json").write_text(json.dumps(report, indent=1) + "\n")


def run():
    references()
    manifest = {}
    jobs = tasks()
    with (
        ProcessPoolExecutor(max_workers=3) as pool,
        zipfile.ZipFile(ROOT / "images.zip", "w") as arc,
    ):
        for k, data, digest, count in pool.map(png, jobs.items(), chunksize=2):
            manifest[k] = {"sha256": digest, "parts": count}
            arc.writestr(zipfile.ZipInfo(k + ".png"), data)
            if len(manifest) % 50 == 0:
                print(len(manifest), flush=True)
    assert set(manifest) == set(jobs)
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")


if __name__ == "__main__":
    run()
