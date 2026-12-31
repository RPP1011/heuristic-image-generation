"""Explain a group's exact squared-distance advantage over its runner-up."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from codec import encode
from scenery.discover import BOOK, describe, features, histogram, nearest


def evidence(ids, centers):
    ids = np.asarray(ids).reshape(1, 64)
    x = np.hstack((histogram(ids), histogram(ids, spatial=True)))[0].astype(float)
    centers = centers.astype(float)
    costs = ((x - centers) ** 2).sum(1)
    a, b = np.argsort(costs)[:2]
    # Each bin's linear term is split equally among its contributors. The
    # constant term is independent of every tile and reported separately.
    bias = (centers[b] ** 2 - centers[a] ** 2).sum()
    bin_terms = 2 * x * (centers[a] - centers[b])
    yy, xx = np.indices((8, 8))
    quadrants = (2 * (yy // 4) + xx // 4).ravel()
    idx = np.stack([ids[0], ids[0] + 48 * (quadrants + 1)])
    counts = np.bincount(idx.ravel(), minlength=len(x))
    tile = (bin_terms[idx] / counts[idx]).sum(0)
    margin = costs[b] - costs[a]
    assert np.isclose(tile.sum() + bias, margin)
    return {
        "group": int(a),
        "runner": int(b),
        "margin": float(margin),
        "bias": float(bias),
        "tiles": ids[0].tolist(),
        "contributions": tile.tolist(),
    }


def infer(grid, book, weights):
    desc = describe(grid[None], book)
    ids = nearest(features(desc, weights, "bag"), weights["bag_tile"])
    return evidence(ids, weights["spatial_scene"])


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("photo")
    args = p.parse_args()
    with Image.open(args.photo) as im:
        im.draft("RGB", (128, 128))
        rgb = np.asarray(im.convert("RGB").resize((128, 128), Image.Resampling.LANCZOS))
    book = np.load("run/book.npy")
    with np.load(BOOK) as weights:
        result = infer(encode(rgb[None], book)[0], book, weights)
    groups = json.loads(Path("run/context_probe.json").read_text())["spatial"][
        "captions"
    ]["clusters"]
    result["associated_words"] = groups[str(result["group"])]["words"]
    print(json.dumps(result, indent=2))
