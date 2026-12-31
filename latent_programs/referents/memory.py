"""Cross-photo gesture scale and appearance likelihoods. No annotation inputs."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import cv2
import numpy as np
import orjson
from scipy.ndimage import gaussian_filter

from contours.stage import CACHE as SPEECH
from contours.support import preview, trace
from quality.data import CACHE as PHOTOS
from quality.data import targets

from .data import CACHE, OUT
from .speech import cues

BINS = ((10, 10, 10), (10, 8), (8, 8))


@lru_cache(maxsize=1)
def rule():
    return np.array(json.loads((OUT / "weights.json").read_text())["weights"]) / 4096


def index(image):
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype("f")
    luma, a, b = cv2.GaussianBlur(lab, (3, 3), 0.8).transpose(2, 0, 1)
    residual = lab[:, :, 0] - cv2.GaussianBlur(luma, (0, 0), 1.7)
    energy = np.sqrt(cv2.GaussianBlur(residual**2, (0, 0), 2.1))
    chroma = np.hypot(a - 128, b - 128)
    texture = np.log1p(energy) * 2
    vals = [
        (luma / 25.6, (a - 128) / 10 + 5, (b - 128) / 10 + 5),
        (luma / 25.6, texture),
        (chroma / 7, texture),
    ]
    return [
        np.ravel_multi_index(
            tuple(
                np.clip(v, 0, n - 1).astype(int)
                for v, n in zip(values, dim, strict=True)
            ),
            dim,
        )
        for values, dim in zip(vals, BINS, strict=True)
    ]


def summarize(indices, event, mention):
    points, weights = trace(event, "fit")
    h, w = indices[0].shape
    xy = points * [w, h]
    center = weights @ xy
    radius = np.sqrt(weights @ np.sum((xy - center) ** 2, axis=1)) / min(h, w)
    # Give each scene bounded weight, regardless of its duration.
    mass = float(np.clip(mention, 0.25, 1.10))
    under = np.zeros((h, w), "f")
    x, y = xy.astype(int).T
    np.add.at(under, (y, x), weights)
    under = cv2.GaussianBlur(under, (0, 0), max(1.6, 0.04 * min(h, w)))
    away = np.exp(-under * under.size * 0.85)
    stats = [np.array([1, mass, mass * np.log(radius + 0.035)])]
    for idx, dims in zip(indices, BINS, strict=True):
        for field in [under, away]:
            hist = np.bincount(idx.ravel(), field.ravel(), minlength=np.prod(dims))
            stats.append(mass * hist / hist.sum())
    return np.concatenate(stats)


def prior(total):
    count, mass, size = total[:3]
    assert count >= 1 and mass > 0
    odds = []
    pos = 3
    for dims in BINS:
        n = int(np.prod(dims))
        hist = total[pos : pos + 2 * n].reshape(2, *dims)
        near, away = gaussian_filter(hist, (0,) + (0.68,) * len(dims))
        floor = (0.9 + 0.015 * mass) / n
        odds.append(np.log((near + floor) / (away + floor)).clip(-2.5, 2.5).ravel())
        pos += 2 * n
    assert pos == len(total)
    return size / mass, odds


def summarize_photo(uid, rows, allowed):
    cv2.setNumThreads(1)
    found = list(cues(rows, allowed))
    if not found:
        return []
    (CACHE / "speech" / (uid + ".json")).write_bytes(orjson.dumps(rows))
    im = preview(cv2.imread(str(PHOTOS / (uid + ".jpg")))[:, :, ::-1].copy())
    indices = index(im)
    out = []
    for event, (x, _) in found:
        score = float(x @ rule())
        out.append((event[0], uid, event[1], score, summarize(indices, event, score)))
    return out


def learn(phase, words, teacher):
    base = phase == "fit"
    data = orjson.loads((SPEECH / (phase + ".json")).read_bytes())
    assert set(data) == (set(targets()["train"]) if base else set(teacher))
    allowed = [words if base else {teacher[k]} for k in data]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = pool.map(
            summarize_photo, data.keys(), data.values(), allowed, chunksize=10
        )
        stats = {w: [] for w in words}
        visits = {w: {} for w in words}
        for photo in rows:
            for w, uid, priority, score, summary in photo:
                assert uid not in visits[w]
                stats[w].append(summary)
                visits[w][uid] = [priority, score]
    assert all(len(v) >= 3 if base else len(v) == 8 for v in stats.values())
    totals = {w: np.sum(stats[w], axis=0) for w in sorted(words)}
    np.savez_compressed(OUT / (phase + "-evidence.npz"), **totals)
    (OUT / (phase + "-mentions.json")).write_text(
        json.dumps(visits, sort_keys=True, indent=1) + "\n"
    )
    print(
        phase,
        sum(len(v) for v in stats.values()),
        sorted((round(v[2] / v[1], 2), w) for w, v in totals.items()),
        flush=True,
    )


if __name__ == "__main__":
    spec = targets()
    (CACHE / "speech").mkdir(parents=True, exist_ok=True)
    learn("fit", set(spec["words"]), {})
    teacher = {k: w for w, ids in spec["lessons"].items() for k in ids}
    assert len(teacher) == 128 and not set(teacher) & set(spec["train"])
    learn("lessons", set(spec["lessons"]), teacher)
