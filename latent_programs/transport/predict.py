"""Precompute all test flows from anonymous full-frame RGB pairs only."""

import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from .data import CACHE, ROOT
from .match import METHODS, compare, encode

BANK = []


def pair(row):
    a, b = row
    out = compare(BANK[a], BANK[b])
    assert np.isfinite(out).all() and abs(out).max() < 512
    return np.rint(out * 64).astype("int16")


def run():
    from multiprocessing import get_context

    from knowledge.fetch import digest

    cv2.setNumThreads(1)
    split = json.loads((ROOT / "split.json").read_bytes())
    assert digest(CACHE / "photos.npy") == split["array"]
    photos = np.load(CACHE / "photos.npy")
    BANK.clear()
    BANK.extend(
        [(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), *encode(im, True)) for im in photos]
    )
    print(len(BANK), "images", flush=True)
    fields = []
    with ProcessPoolExecutor(max_workers=3, mp_context=get_context("fork")) as pool:
        for pred in pool.map(pair, split["pairs"], chunksize=24):
            fields.append(pred)
            if len(fields) % 1000 == 0:
                print(len(fields), flush=True)
    all_fields = np.stack(fields)
    for i in range(0, len(fields), 1500):
        chunk = all_fields[i : i + 1500]
        np.savez_compressed(
            ROOT / f"fields-{i:05}.npz", methods=METHODS, delta=chunk, scale=64
        )
    print(all_fields.shape, flush=True)


if __name__ == "__main__":
    run()
