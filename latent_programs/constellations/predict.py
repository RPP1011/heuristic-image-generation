"""Precompute anonymous fields on full and stripe-hidden pairs."""

import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import cv2
import numpy as np

from knowledge.fetch import digest

from .data import CACHE, ROOT
from .match import METHODS, descriptor, hide, prediction

BANK = []


def pair(row):
    i, (a, b) = row
    raw, _, masked = BANK[a]
    destination, mirror, _ = BANK[b]
    fields = []
    flags = []
    for left in (raw, masked[i % 4]):
        field, flip = prediction(left, destination, mirror, controls=True)
        assert np.isfinite(field).all() and abs(field).max() < 512
        fields.append(np.rint(field * 64).astype("int16"))
        flags.append(flip)
    return np.stack(fields), flags


def run():
    cv2.setNumThreads(1)
    split = json.loads((ROOT / "split.json").read_bytes())
    assert digest(CACHE / "photos.npy") == split["array"]
    BANK.clear()
    for image in np.load(CACHE / "photos.npy"):
        BANK.append(
            (
                descriptor(image),
                descriptor(image[:, ::-1].copy()),
                [descriptor(hide(image, k)) for k in range(4)],
            )
        )
    print(len(BANK), "images", flush=True)
    count = 0
    batch = []

    def write():
        delta, flags = zip(*batch, strict=True)
        np.savez_compressed(
            ROOT / f"fields-{count - len(batch):05}.npz",
            methods=METHODS,
            delta=np.stack(delta),
            flipped=flags,
            scale=64,
        )
        print(count, flush=True)
        batch.clear()

    with ProcessPoolExecutor(max_workers=3, mp_context=get_context("fork")) as workers:
        for out in workers.map(pair, enumerate(split["pairs"]), chunksize=12):
            batch.append(out)
            count += 1
            if len(batch) == 1000:
                write()
    if batch:
        write()
    assert count == 5384


if __name__ == "__main__":
    run()
