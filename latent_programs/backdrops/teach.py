"""Estimate joint moments on the original RGB split with equal sites per photo."""

import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from quality.data import CACHE as PHOTOS
from quality.data import targets

from .data import ROOT
from .haar import BINS, DIM, LEVELS, features, neighborhood, orient, split


def photo(path):
    rgb = cv2.imread(str(path))
    gray = cv2.cvtColor(
        cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
    )
    return gray.astype("f")


def samples(uid):
    cv2.setNumThreads(1)
    y = photo(PHOTOS / (uid + ".jpg"))
    stats = []
    for n in reversed(LEVELS):
        y, detail = split(y)
        step = n // 32
        iy = (int(uid) // step) % step
        ix = int(uid) % step
        x, code, vertical = features(neighborhood(y, step, (iy, ix)))
        d = orient(detail[iy::step, ix::step], vertical)
        obs = np.concatenate([x, d], axis=2).astype(float)
        batches = [obs[code == k] for k in range(len(BINS) + 1)]
        stats.append([(len(r), r.T @ r) for r in batches])
    return stats[::-1]


def learn():
    ids = sorted(targets()["train"])
    assert len(set(ids)) == len(ids) == 6060
    counts = np.zeros((len(LEVELS), len(BINS) + 1), int)
    totals = np.zeros((*counts.shape, DIM + 3, DIM + 3), float)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for i, values in enumerate(pool.map(samples, ids, chunksize=12)):
            for j, level in enumerate(values):
                for k, (count, outer) in enumerate(level):
                    counts[j, k] += count
                    totals[j, k] += outer
            if (i + 1) % 1000 == 0:
                print(i + 1, flush=True)
    assert (counts.sum(1) == len(ids) * 1024).all()
    summary = {
        n: {
            "counts": counts[i].tolist(),
            "moments": (totals[i] / counts[i, :, None, None]).round(7).tolist(),
        }
        for i, n in enumerate(LEVELS)
    }
    ROOT.mkdir(exist_ok=True, parents=True)
    (ROOT / "moments.json").write_text(
        json.dumps(summary, separators=(",", ":")) + "\n"
    )
    print(counts)


if __name__ == "__main__":
    learn()
