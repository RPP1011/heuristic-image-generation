"""Only RGB reaches the tracker. Collect statistics for a small, bounded fit."""

import itertools
import json
from pathlib import Path

import cv2
import numpy as np

from codec import normalize
from motion.source import get, scenes

OUT = Path("run/assemblies")
CACHE = Path("cache/assemblies")
HIDDEN = (11, 17, 23)
DELTA = np.array([[x, y] for y in (-8, 0, 8) for x in (-8, 0, 8) if y or x])
GRID = (
    np.stack(np.meshgrid(np.arange(8, 121, 8), np.arange(8, 121, 8)), -1)
    .reshape(-1, 2)
    .astype(float)
)


def films():
    from knowledge.fetch import ROOT, selected_videos, video_split

    for i in (1, 2):
        for d in scenes("train", i):
            yield "movi/" + str(d["id"]), d["rgb"]
    for k, v in sorted(selected_videos(32).items()):
        if k in video_split()[0]:
            yield (
                "ovis/" + k,
                np.stack([np.load(ROOT / "ovis" / k / (n + ".npy")) for n in v]),
            )
    with np.load("cache/motion/real.npz") as f:
        for name, rgb in zip(f["ids"], f["rgb"], strict=True):
            yield "uco/" + str(name), rgb


def sample(a, p):
    shape = p.shape[:-1]
    out = cv2.remap(
        a,
        p.reshape(-1, 1, 2).astype("f"),
        None,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return out.reshape(*shape, *a.shape[2:])


def patch(im, p):
    low = cv2.resize(im.astype("f"), (32, 32), interpolation=cv2.INTER_AREA)
    xy = np.stack(np.meshgrid(np.arange(4), np.arange(4)), -1).reshape(16, 2)
    return sample(low, (p[:, None] + 0.5) / 4 - 2 + xy)


def flow(a, b):
    return cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST).calc(a, b, None)


def predictors(im, p, velocity, back):
    # local motion votes anchored to the previous image
    q = p[:, None] + DELTA
    v = sample(velocity, p)
    u = sample(velocity, q)
    dc = sample(im, q).astype("f") - sample(im, p)[:, None]
    w = np.exp(-np.square(dc / 40).mean(-1))
    smooth = u.mean(1)
    similar = (u * w[..., None]).sum(1) / (w.sum(1)[:, None] + 1e-6)
    err = np.linalg.norm(v + sample(back, p + v), axis=1, keepdims=True)
    trust = np.exp(-err / 2)
    return np.stack(
        [v, smooth, similar, v * trust, smooth * trust, similar * trust], axis=-1
    )


def prepare():
    OUT.mkdir(exist_ok=True, parents=True)
    CACHE.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    rng = np.random.default_rng(17)
    gram = np.zeros((7, 7))
    samples = []
    ids = {}
    for name, movie in films():
        gray = [cv2.cvtColor(a, cv2.COLOR_RGB2GRAY) for a in movie]
        flows = [flow(a, b) for a, b in itertools.pairwise(gray)]
        n = 0
        for t, (first, second) in enumerate(itertools.pairwise(flows)):
            back = flow(gray[t + 1], gray[t])
            p = GRID + rng.uniform(-2, 2, GRID.shape)
            q = p + sample(first, p)
            r = q + sample(second, q)
            x, y, z = [patch(im, xy) for im, xy in zip(gray[t : t + 3], (p, q, r))]
            a, b, c = map(normalize, (x, y, z))
            keep = (
                ((a * b).mean(1) > 0.7)
                & ((a * c).mean(1) > 0.6)
                & (x.std(1) > 9)
                & (np.linalg.norm(q + sample(back, q) - p, axis=1) < 1.5)
                & ((r > 7) & (r < 121)).all(1)
            )
            samples.append(normalize((a + b + c)[keep]))
            n += int(keep.sum())
            xx = predictors(movie[t], p, first, back)
            yy = sample(second, q)
            mat = np.concatenate([xx, yy[..., None]], -1).reshape(-1, 7).astype(float)
            gram += mat.T @ mat
        ids[name] = n
    # Compress similar tracks to weighted microclusters before transport.
    data = np.concatenate(samples)
    cv2.setRNGSeed(101)
    term = (cv2.TERM_CRITERIA_MAX_ITER, 18, 0.001)
    _, label, centers = cv2.kmeans(data, 512, None, term, 1, cv2.KMEANS_RANDOM_CENTERS)
    stats = {
        "gram": gram.round(4).tolist(),
        "count": np.bincount(label[:, 0]).tolist(),
        "centers": np.rint(normalize(centers) * 32).astype(int).tolist(),
    }
    (OUT / "statistics.json").write_text(
        json.dumps(stats, separators=(",", ":")) + "\n"
    )
    meta = {
        "tracks": ids,
        "shards": {
            f"{s}{i}": get(s, i)
            for s, inds in [("train", (1, 2)), ("test", (24, 25))]
            for i in inds
        },
    }
    (OUT / "tracks.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(len(ids), len(data))


def trace(movie, p, coeff):
    """Chained addresses and one-step causal forecasts, no target frames."""
    src = 3
    cur = p.copy()
    for t in range(4, 24):
        if t in HIDDEN:
            continue
        a, b = [cv2.cvtColor(movie[i], cv2.COLOR_RGB2GRAY) for i in [src, t]]
        forward = flow(a, b)
        if t + 1 in HIDDEN:
            terms = predictors(movie[src], cur, forward, flow(b, a)) / (t - src)
        cur = cur + sample(forward, cur)
        if t + 1 in HIDDEN:
            yield (
                t + 1,
                {
                    "fixed": p,
                    "chain": cur,
                    "velocity": cur + terms[..., 0],
                    "local": cur + terms @ coeff,
                },
            )
        src = t


if __name__ == "__main__":
    prepare()
