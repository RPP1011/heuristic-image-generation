"""Run both tests without reading keypoint annotations or erased pixels for scoring."""

import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from consensus.video import video_sources
from constellations.data import CACHE as IMAGES
from constellations.data import ROOT as PREVIOUS
from constellations.fill import METHODS as EARLIER
from constellations.fill import infer, photos, target
from constellations.match import descriptor, hide, prediction
from knowledge.fetch import digest

from .data import ROOT
from .matcher import solve

METHODS = [*EARLIER, "local", "exchanged", "paths"]
PAIRS = [(1, 3), (3, 1), (6, 8), (8, 6)]
SCALE = 64


def masked(image, k):
    return hide(image.transpose(1, 0, 2), k).transpose(1, 0, 2).copy()


def clip_tasks():
    for uid, paths in video_sources().items():
        for i, (a, b) in enumerate(PAIRS):
            yield uid, i, paths[a], paths[b]


def pack(fields):
    array = np.stack(fields)
    assert abs(array).max() < 512
    return np.rint(SCALE * array).astype("int16")


def clip(job):
    cv2.setNumThreads(1)
    _, i, a, b = job
    left = descriptor(masked(np.load(a), i))
    im = np.load(b)
    right = [descriptor(im), descriptor(im[:, ::-1].copy())]
    old, mirror = prediction(left, *right, controls=True)
    dest = right[int(mirror)]
    fills = infer(old[-1], left, dest, mirror)
    extra = solve(left, dest, mirror, True)
    return pack([*old[:3], old[-1], *fills, *extra]), mirror


def pair(job):
    cv2.setNumThreads(1)
    i, (a, b), mirror = job
    left = descriptor(masked(photos()[a], i % 4))
    return pack(solve(left, target(b, bool(mirror)), bool(mirror), True))


def run():
    ROOT.mkdir(exist_ok=True, parents=True)
    doc = json.loads((PREVIOUS / "held.json").read_bytes())
    assert digest(IMAGES / "held.npy") == doc["array"]
    with np.load(PREVIOUS / "filled.npz") as f:
        assert f["methods"].tolist() == EARLIER and f["scale"] == SCALE
        flips = f["flipped"]
    jobs = [(i, g, m) for i, (g, m) in enumerate(zip(doc["pairs"], flips, strict=True))]
    with ProcessPoolExecutor(3) as pool:
        cases = list(clip_tasks())
        values, flags = zip(*pool.map(clip, cases, chunksize=4), strict=True)
        np.savez_compressed(
            ROOT / "clips.npz",
            jobs=cases,
            methods=METHODS,
            scale=SCALE,
            delta=values,
            mirror=flags,
        )
        print("clips", len(values), flush=True)
        out = []
        for v in pool.map(pair, jobs, chunksize=6):
            out.append(v)
            if len(out) % 256 == 0:
                print(len(out), flush=True)
    np.savez_compressed(
        ROOT / "spair.npz", methods=METHODS[-3:], scale=SCALE, delta=out, mirror=flips
    )


if __name__ == "__main__":
    run()
