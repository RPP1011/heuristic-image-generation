"""Direct appearance votes at every image location, including disconnected ones."""

import hashlib
import json
import multiprocessing
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from contrastive.propose import training
from contrastive.scale.data import PANELS
from contrastive.scale.data import ROOT as ARCHIVE
from discovery.review import SET
from recurrence.propose import read, support

ROOT = Path("run/reach")
METHODS = ["distance", "local", "exchange", "word", "local_exchange", "local_word"]
SIZE = 32
POINTS = 16
Q = 127
BANK = None
REFS = None


def describe(rgb):
    """Encode local Lab, contrast and two oriented texture histograms on a common grid."""
    lab = cv2.cvtColor(
        cv2.resize(rgb, (64, 64), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2LAB
    ).astype("f")
    y = lab[..., 0]
    dx = cv2.Sobel(y, cv2.CV_32F, 1, 0, scale=1 / 8)
    dy = cv2.Sobel(y, cv2.CV_32F, 0, 1, scale=1 / 8)
    mag, angle = cv2.cartToPolar(dx, dy)
    bins = angle * (6 / np.pi)
    hist = np.stack(
        [np.maximum(0, 1 - abs((bins - j + 3) % 6 - 3)) * mag for j in range(6)],
        axis=-1,
    )
    color = cv2.GaussianBlur(lab, (5, 5), 1.0)
    parts = [
        np.ones_like(y)[..., None],
        np.tanh((color - np.float32([128] * 3)) / np.float32([78, 36, 36])),
        0.60 * np.tanh((color - color.mean((0, 1))) / np.float32([58, 30, 30])),
    ]
    for sigma in (1.1, 3.2):
        H = cv2.GaussianBlur(hist, (0, 0), sigma)
        total = H.sum(-1, keepdims=True)
        parts.extend(
            [
                1.2 * np.sqrt(np.maximum(0, H) / (total + 2)),
                0.46 * (np.log1p(total) - 2.5),
            ]
        )
    x = cv2.resize(
        np.concatenate(parts, axis=2), (SIZE, SIZE), interpolation=cv2.INTER_AREA
    )
    x /= np.linalg.norm(x, axis=-1, keepdims=True)
    return np.rint(x * Q).astype("i1")


def sample(mask):
    indices = np.flatnonzero(mask)
    if not len(indices):
        raise ValueError("empty reference")
    return indices[(2 * np.arange(POINTS) + 1) * len(indices) // (2 * POINTS)]


def distance(mask):
    if not mask.any():
        return np.full(mask.shape, 46, np.float32)
    return cv2.distanceTransform(
        (~mask).astype("uint8"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
    )


def take(x, mask, d):
    if not mask.any() or mask.all():
        return None
    bg = d >= max(1.0, float(d.max()) * 0.52)
    return x.reshape(SIZE * SIZE, -1)[np.stack([sample(mask), sample(bg)])]


def index(item):
    cv2.setNumThreads(1)
    _, uid, pairs, _ = item
    x = describe(read(uid, True))
    rows = []
    for w, _ in pairs:
        area = (
            cv2.resize(
                np.load(support(uid, w)), (SIZE, SIZE), interpolation=cv2.INTER_AREA
            )
            >= 0.5
        )
        rows.append((uid, w, take(x, area, distance(area))))
    return rows


def references(ids, names):
    grouped = defaultdict(list)
    for i, (k, w) in enumerate(zip(ids, names, strict=True)):
        grouped[w].append(i)
    primary = sorted(SET["words"])
    order = primary + sorted(SET["lessons"])
    assert set(order) == set(grouped)
    out = {}
    for j, w in enumerate(order):
        other = primary[(1 + j) % len(primary)]
        n = min(8, len(grouped[w]), len(grouped[other]))
        assert w != other and n

        def pick(term, n=n):
            def key(i):
                return hashlib.sha256(f"994217/{ids[i]}/{term}".encode()).digest()

            return sorted(grouped[term], key=key)[:n]

        out[w] = {"rival": other, "exchange": pick(other), "word": pick(w)}
    return out


def affinity(x, patches):
    # Use equal independent votes per photograph, with a maximum inside each class.
    if patches is None:
        return np.zeros((SIZE, SIZE), np.float32)
    bank = np.float32(patches).reshape(-1, x.shape[-1])
    similarity = x.reshape(SIZE * SIZE, -1).astype("f") @ bank.T
    best = similarity.reshape(SIZE, SIZE, -1, 2, POINTS).max(-1)
    return ((best[..., 0] - best[..., 1]) / (Q * Q)).mean(2)


def scores(x, mask, refs, bank):
    d = distance(mask)
    local = affinity(x, take(x, mask, d))
    other = affinity(x, bank[refs["exchange"]])
    word = affinity(x, bank[refs["word"]])
    values = np.stack(
        [-d / 46, local, other, word, (local + other) * 0.5, (local + word) * 0.5]
    )
    assert np.isfinite(values).all()
    return np.rint(values * 15000).clip(-32767, 32767).astype("i2")


def expand(mask, values):
    eligible = np.flatnonzero(~mask)
    n = max(1, (int(mask.sum()) + 4) // 5)
    ranks = np.argsort(
        -values.reshape(len(values), -1)[:, eligible], axis=1, kind="stable"
    )
    flags = np.zeros((len(values), mask.size), bool)
    np.put_along_axis(flags, eligible[ranks[:, :n]], True, axis=1)
    return flags.reshape(len(values), *mask.shape)


def job(item):
    cv2.setNumThreads(1)
    split, uid, entries = item
    rgb = cv2.imread(str(Path("cache", split, uid + ".png")))[:, :, ::-1].copy()
    x = describe(rgb)
    rows = []
    for j, w, old in entries:
        field = scores(x, old, REFS[w], BANK)
        flags = expand(old, field)
        # Store only affinity scores. Distances are deterministically recoverable.
        rows.append((j, field[1:], np.packbits(flags, axis=-1)))
    return rows


def run():
    global REFS, BANK
    ROOT.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    options = {"max_workers": 3, "mp_context": multiprocessing.get_context("fork")}
    with ProcessPoolExecutor(**options) as pool:
        data = [t for group in pool.map(index, training(), chunksize=12) for t in group]
    omitted = [[k, w] for k, w, v in data if v is None]
    ids, names, codes = zip(*(t for t in data if t[2] is not None), strict=True)
    BANK = np.stack(codes)
    REFS = references(ids, names)
    print(len(data), len(omitted), BANK.shape, flush=True)
    np.savez_compressed(ROOT / "memory.npz", ids=ids, names=names, codes=BANK)
    (ROOT / "references.json").write_text(
        json.dumps({"omitted": omitted, "terms": REFS}, indent=1) + "\n"
    )
    seen = {k for k, _, _ in data} | set(SET["train"])
    with ProcessPoolExecutor(**options) as pool:
        for split in PANELS:
            with np.load(ARCHIVE / (split + ".npz")) as f:
                ids, names = f["ids"], f["names"]
                old = np.unpackbits(f["fields"][:, 0], axis=-1).astype(bool)
            assert not seen.intersection(ids)
            seen.update(ids)
            groups = defaultdict(list)
            for j, (k, w, m) in enumerate(zip(ids, names, old, strict=True)):
                groups[str(k)].append((j, str(w), m))
            rows = []
            for i, part in enumerate(
                pool.map(job, [(split, k, v) for k, v in groups.items()], chunksize=8),
                1,
            ):
                rows.extend(part)
                if i % 600 == 0:
                    print(split, i, flush=True)
            rows.sort(key=lambda t: t[0])
            assert [j for j, _, _ in rows] == list(range(len(ids)))
            # Keep scores quantized to two bytes per site for the final forecast and ranking.
            np.savez_compressed(
                ROOT / (split + ".npz"),
                ids=ids,
                names=names,
                methods=METHODS,
                added=np.stack([v for _, _, v in rows]),
                evidence=np.stack([v for _, v, _ in rows]),
            )
            print(split, len(rows), flush=True)


if __name__ == "__main__":
    run()
