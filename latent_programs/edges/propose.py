"""Conditional two-way changes with a fixed distance prior and independent word votes."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from contrastive.propose import training
from reach.propose import ARCHIVE, PANELS, describe, distance, scores
from reach.propose import ROOT as MEMORY
from recurrence.propose import read, support
from seams.cut import segment

from .data import METHODS, ROOT


def signed(mask):
    delta = distance(~mask) - distance(mask)
    return delta - 0.5 * np.sign(delta)


def conductance(rgb):
    coarse = cv2.resize(rgb, (32, 32), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(coarse, cv2.COLOR_RGB2LAB).astype("f")
    lab[..., 1:] *= 1.5
    out = []
    for axis in (0, 1):
        delta = lab - np.roll(lab, -1, axis)
        gap = (delta * delta).sum(-1)
        out.append((0.043 + 0.49 / (1 + gap / 390)).astype("d"))
    return out


def evidence(mask, raw):
    d = signed(mask)
    local, other, word = raw[:3].astype("f") / 15000
    # A term's recurring color can cover the entire scene. Center each
    # vote before combining it with a weak signed distance prior.
    loc = 0.54 * np.tanh((local - 0.015) / 0.112)

    def vote(field):
        return 0.50 * np.tanh((field - field.mean()) / 0.061)

    spatial = 0.26 * np.clip(d, -6, 6)
    return np.stack(
        [
            spatial,
            spatial + loc,
            spatial + loc + vote(other),
            spatial + loc + vote(word),
        ]
    )


def decide(mask, raw, links, *, all_controls=True):
    if not mask.any() or mask.all():
        return np.stack([mask] * (len(METHODS) if all_controls else 1))
    d = signed(mask)
    z = evidence(mask, raw)
    z[:, d > 4] = 48
    z[:, d < -4] = -48
    # Even a one-cell object has one center that the cut must retain.
    z.reshape(len(z), -1)[:, d.argmax()] = 48
    if not all_controls:
        return np.stack([segment(z[-1], links)])
    return np.stack([mask, *[segment(field, links) for field in z]])


@lru_cache(maxsize=1)
def memory():
    with np.load(MEMORY / "memory.npz") as f:
        return (
            f["ids"],
            f["codes"],
            json.loads((MEMORY / "references.json").read_bytes())["terms"],
        )


def source(job):
    _, uid, pairs, _ = job
    cv2.setNumThreads(1)
    ids, bank, refs = memory()
    rgb = read(uid, True)
    x = describe(rgb)
    links = conductance(rgb)
    rows = []
    for word, _ in pairs:
        seed = np.load(support(uid, word))
        mask = cv2.resize(seed, (32, 32), interpolation=cv2.INTER_AREA) >= 0.5
        info = refs[word]
        reference = {
            k: [i for i in info[k] if ids[i] != uid] for k in ["exchange", "word"]
        }
        assert min(map(len, reference.values())) >= 1
        raw = scores(x, mask, reference, bank)[1:]
        revised = decide(mask, raw, links, all_controls=False)[0]
        rows.append((uid, word, mask, revised, len(reference["word"])))
    return rows


def heldout(job):
    split, k, mask, field = job
    cv2.setNumThreads(1)
    rgb = cv2.imread(str(Path("cache", split, str(k) + ".png")))[:, :, ::-1].copy()
    return np.packbits(decide(mask, field, conductance(rgb)), axis=-1)


@lru_cache(maxsize=1)
def changes():
    with np.load(ROOT / "sources.npz") as f:
        pairs = np.unpackbits(f["fields"], axis=-1).astype("f")
        return {
            (str(k), str(w)): d[1] - d[0]
            for k, w, d in zip(f["ids"], f["names"], pairs, strict=True)
        }


def mask(uid, w):
    seed = np.load(support(uid, w))
    delta = changes()[uid, w]
    if not delta.any():
        return seed
    h, b = seed.shape
    # Preserve the previous continuous estimate away from changed cells.
    change = cv2.resize(delta, (b, h), interpolation=cv2.INTER_LINEAR)
    result = np.clip(seed + change, 0, 1)
    if result.max() < 0.5 or (result >= 0.5).all():
        return seed
    return result


def run():
    cv2.setNumThreads(1)
    ROOT.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        data = [
            row for batch in pool.map(source, training(), chunksize=8) for row in batch
        ]
        ids, names, a, b, n = zip(*data, strict=True)
        pairs = np.stack([a, b], axis=1)
        np.savez_compressed(
            ROOT / "sources.npz",
            ids=ids,
            names=names,
            fields=np.packbits(pairs, axis=-1),
            references=n,
        )
        print(
            "sources",
            len(ids),
            (pairs[:, 0] != pairs[:, 1]).any((1, 2)).sum(),
            flush=True,
        )
        for split in PANELS:
            file = split + ".npz"
            with np.load(MEMORY / file) as f, np.load(ARCHIVE / file) as g:
                ids, names = f["ids"], f["names"]
                for k in ("ids", "names"):
                    np.testing.assert_array_equal(f[k], g[k])
                old = np.unpackbits(g["fields"][:, 0], axis=-1).astype(bool)
                raw = f["evidence"]
            rows = [(split, k, m, v) for k, m, v in zip(ids, old, raw, strict=True)]
            field = np.stack(list(pool.map(heldout, rows, chunksize=12)))
            np.testing.assert_array_equal(np.packbits(old, axis=-1), field[:, 0])
            np.savez_compressed(
                ROOT / file, methods=METHODS, fields=field, ids=ids, names=names
            )
            print(
                split,
                len(ids),
                (field[:, 0] != field[:, -1]).any((1, 2)).sum(),
                flush=True,
            )


if __name__ == "__main__":
    run()
