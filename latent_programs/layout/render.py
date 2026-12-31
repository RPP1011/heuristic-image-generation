"""Decode all layouts, compare to the existing archive, and check invariants."""

import hashlib
import io
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from zipfile import ZipFile, ZipInfo

import cv2
from PIL import Image

from backdrops import mean as baseline
from discovery.geometry import decode
from discovery.review import tasks
from framing import generate as prior
from framing.report import measure
from quality.render import references

from . import generate, mean, shuffled
from .data import ROOT
from .place import MODES, place

MODELS = (prior, mean, shuffled, generate)
COORDS = ("x", "y", "width", "height")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def frame(z):
    return [[g[k] for k in COORDS] for g in z["groups"][1:]]


def worker(item):
    cv2.setNumThreads(1)
    key, (kind, terms, seed) = item
    prompt = " ".join(terms)
    original = baseline.plan(prompt, seed)
    if kind == "base":
        assert original == baseline.plan(prompt, seed, lessons=False)
    n = sum(len(g["parts"]) for g in original["groups"])
    row = {}
    files = []
    for mode in MODES:
        if kind != "pair" and files:
            files.append(files[0])
            continue
        z = {**original, "groups": [g.copy() for g in original["groups"]]}
        if kind == "pair":
            a, r, b = terms
            place(z["groups"][1:], [a, b], r.split()[0], seed, mode)
            assert z["groups"][0] == original["groups"][0]
            for before, after in zip(
                original["groups"][1:], z["groups"][1:], strict=True
            ):
                assert all(before[k] == v for k, v in after.items() if k not in COORDS)
            row[mode] = {"frames": frame(z), "values": measure(z, r)}
        image = io.BytesIO()
        Image.fromarray(decode(z)).save(image, format="PNG")
        files.append(image.getvalue())
        if kind == "pair":
            for g in z["groups"][1:]:
                del g["x"], g["y"]
            row[mode]["except_xy"] = sha(json.dumps(z, separators=(",", ":")).encode())
    return key, n, files, row


def run():
    old = json.loads((prior.ROOT / "manifest.json").read_text())
    for model in MODELS[1:]:
        model.ROOT.mkdir(exist_ok=True, parents=True)
        references(model.ROOT, model.plan)
    suite = tasks()
    rows = {}
    manifests = [{} for _ in MODELS[1:]]
    with ExitStack() as stack:
        archives = [
            stack.enter_context(ZipFile(m.ROOT / "images.zip", "w")) for m in MODELS[1:]
        ]
        with ProcessPoolExecutor(max_workers=3) as pool:
            for key, n, files, record in pool.map(worker, suite.items(), chunksize=3):
                assert old[key] == {"sha256": sha(files[0]), "parts": n}
                for f, manifest, arc in zip(
                    files[1:], manifests, archives, strict=True
                ):
                    manifest[key] = {"sha256": sha(f), "parts": n}
                    arc.writestr(ZipInfo(key + ".png"), f)
                if record:
                    rows[key] = record
                if len(manifests[0]) % 50 == 0:
                    print(len(manifests[0]), flush=True)
    assert len(rows) == 200
    for model, manifest in zip(MODELS[1:], manifests, strict=True):
        assert len(manifest) == 520
        (model.ROOT / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    (ROOT / "rows.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    run()
