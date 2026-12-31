"""Language-blind RGB windows at the median position of a spoken interval."""

import hashlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import orjson

from claims.data import ROOT as PRIOR
from contours.timing import events
from discovery.review import SET
from recurrence.propose import read
from referents.data import CACHE as SPEECH

from .data import CACHE, PANEL, ROOT

WORDS = [*SET["words"], *SET["lessons"]]
BASE = len(SET["words"])
SCALE = 4096


def fold(uid):
    return (
        int.from_bytes(
            hashlib.sha256(("patchvote/" + uid).encode()).digest()[:8], "little"
        )
        % 5
    )


def unit(x):
    return (x / max(1e-6, np.linalg.norm(x))).astype("f")


def crop(rgb, point, size):
    h, w = rgb.shape[:2]
    t = np.moveaxis(np.indices((32, 32))[::-1], 0, -1)
    grid = (point * [w, h] - 0.5 + (t - 15.5) * (min(h, w) * size / 32)).astype("f")
    return cv2.remap(
        rgb, grid, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
    )


def describe(rgb, point):
    blocks = [[], [], []]
    for size in (0.29, 0.61):
        lab = cv2.cvtColor(crop(rgb, point, size), cv2.COLOR_RGB2LAB)
        hist = cv2.calcHist(
            [lab], [0, 1, 2], None, [5, 6, 6], [0, 256, 48, 208, 48, 208]
        )
        blocks[0].append(unit(np.sqrt(hist.ravel())))
        gray = lab[..., 0].astype("f")
        x, y = [cv2.Sobel(gray, cv2.CV_32F, *d, scale=1 / 8) for d in [(1, 0), (0, 1)]]
        mag, angle = cv2.cartToPolar(x, y)
        phase = angle[..., None] * (8 / np.pi) - np.arange(8)
        edges = np.maximum(0, 1 - abs((phase + 4) % 8 - 4)) * np.sqrt(mag[..., None])
        hog = edges.reshape(4, 8, 4, 8, 8).mean((1, 3))
        reflected = hog[:, ::-1][:, :, (-np.arange(8)) % 8]
        blocks[1].append(unit((hog + reflected).ravel()))
        texture = []
        for scale in (0.8, 2.0, 4.0):
            residual = gray - cv2.GaussianBlur(gray, (0, 0), scale)
            power = np.sqrt((residual**2).mean() + 1.0)
            moments = [np.log(power)]
            for dy, dx in (
                (1, 0),
                (0, 1),
                (2, 0),
                (0, 2),
                (4, 0),
                (0, 4),
                (2, 2),
                (4, 4),
            ):
                a = residual[: 32 - dy, : 32 - dx]
                b = residual[dy:, dx:]
                c = residual[dy:, : 32 - dx]
                d = residual[: 32 - dy, dx:]
                moments.append((np.mean(a * b) + np.mean(c * d)) / (2 * power**2))
            texture.extend(moments)
        blocks[2].append(np.array(texture, "f"))
    return [np.rint(np.concatenate(v) * SCALE).astype("i2") for v in blocks]


def one(item):
    cv2.setNumThreads(1)
    split, uid, words, rows = item
    if split == "sources":
        rows = orjson.loads((SPEECH / "speech" / (uid + ".json")).read_bytes())
    terms = sorted(events(rows, words), key=lambda v: v[0])
    if split == "sources":
        assert {v[0] for v in terms} == words
    elif len(terms) < 2:
        return []
    rgb = (
        read(uid, True)
        if split == "sources"
        else cv2.imread(str(Path("cache", split, uid + ".png")))[:, :, ::-1].copy()
    )
    out = []
    for term, _, p, *_ in terms:
        xy = (p + 0.5) / 32
        real = describe(rgb, xy)
        shifted = describe(rgb, (xy + 0.5) % 1)
        out.append((uid, term, p, real, shifted))
    return out


def jobs(split):
    if split == "sources":
        with np.load(PRIOR / "sources.npz") as f:
            entries = defaultdict(set)
            for k, w in zip(f["ids"].tolist(), f["words"].tolist(), strict=True):
                entries[k].add(w)
        for uid, words in sorted(entries.items()):
            yield split, uid, words, None
    else:
        data = orjson.loads(Path("cache", split, "test.json").read_bytes())
        for uid, rows in sorted(data.items()):
            yield split, uid, set(WORDS), rows


def run(split):
    CACHE.mkdir(exist_ok=True, parents=True)
    ROOT.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(2) as pool:
        rows = [v for batch in pool.map(one, jobs(split), chunksize=6) for v in batch]
    uid, term, pos, actual, displaced = zip(*rows, strict=True)
    assert len(set(zip(uid, term, strict=True))) == len(uid)
    target = ROOT if split == "sources" else CACHE
    blocks = {
        name: np.stack(v)
        for name, v in zip(
            ["color", "edge", "texture"], zip(*actual, strict=True), strict=True
        )
    }
    if split != "sources":
        blocks.update(
            {
                "shift_" + name: np.stack(v)
                for name, v in zip(
                    ["color", "edge", "texture"],
                    zip(*displaced, strict=True),
                    strict=True,
                )
            }
        )
    np.savez_compressed(
        target / (split + "-features.npz"),
        ids=uid,
        words=term,
        positions=pos,
        folds=[fold(k) for k in uid],
        **blocks,
    )
    print(split, len(rows), len(set(uid)), flush=True)


if __name__ == "__main__":
    import sys

    for k in sys.argv[1:] or ["sources", "recurrence", "coherence", "extent", PANEL]:
        run(k)
