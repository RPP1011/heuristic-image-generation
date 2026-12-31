"""Use the estimated gesture area alone to decide whether to refine the support."""

import hashlib
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import orjson

from contours.support import path_shape, trace
from contrastive.data import ROOT as PRIOR
from contrastive.propose import training
from contrastive.reference import Bank
from contrastive.support import estimate
from distinctive.data import SPLITS
from recurrence.propose import read, support
from referents.data import CACHE as SOURCE
from seams.cut import links

from .data import METHODS, PANELS, ROOT

BANK = None


def heldout(split):
    file, method = ("proposals", "structure") if split == "extent" else SPLITS[split]
    with np.load(Path("run", split, file + ".npz")) as f:
        grouped = {}
        for k, w, b in zip(
            f["ids"],
            f["names"],
            f["fields"][:, f["methods"].tolist().index(method)],
            strict=True,
        ):
            grouped.setdefault(str(k), []).append((str(w), b))
    speech = orjson.loads(Path("cache", split, "test.json").read_bytes())
    assert not speech.keys() & BANK.tokens.keys()
    for k, pairs in grouped.items():
        yield split, k, pairs, speech[k]


def one(job):
    cv2.setNumThreads(1)
    split, k, pairs, rows = job
    if split is None:
        image = read(k, True)
        rows = orjson.loads((SOURCE / "speech" / (k + ".json")).read_bytes())
    else:
        image = cv2.imread(str(Path("cache", split, k + ".png")))[:, :, ::-1].copy()
    h, b = image.shape[:2]
    gestures = BANK.gestures(rows, {w for w, _ in pairs})
    result = []
    data = image, None, None, links(image)
    for w, bits in pairs:
        v = BANK.rival(k, w, gestures)
        ev = gestures[w][0]
        other = gestures[v][0] if v else None
        _, axes, _, _ = path_shape(*trace(ev, "fit"), (h, b))
        fraction = float(np.pi * np.prod(axes) / (h * b))
        if split is None:
            seed = np.load(support(k, w))
        else:
            seed = cv2.resize(np.unpackbits(bits, axis=-1).astype("f"), (b, h))
        mask = estimate(data, seed, ev, other, None, None, spatial=True)
        if split is None:
            field = np.packbits(mask)
            result.append(
                (k, w, fraction, (h, b), np.pad(field, (0, 2048 - len(field))))
            )
        else:
            pred = (
                cv2.resize(mask.astype("f"), (32, 32), interpolation=cv2.INTER_AREA)
                >= 0.5
            )
            result.append((k, w, fraction, bits, np.packbits(pred, axis=-1)))
    return result


def controls(ids, names, fraction, original, refined):
    def priority(i):
        return hashlib.sha256(f"319741/{ids[i]}/{names[i]}".encode()).digest()

    active = np.array(fraction) < 1 / 16
    perm = np.zeros(len(ids), bool)
    perm[sorted(range(len(ids)), key=priority)[: active.sum()]] = True
    tiny = np.unpackbits(original, axis=-1).sum((1, 2)) < 64

    def apply(flag):
        return np.where(flag[:, None, None], refined, original)

    return np.stack(
        [original, refined, apply(tiny), apply(perm), apply(active)], axis=1
    )


def run():
    global BANK
    BANK = Bank()
    ROOT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(
        max_workers=2, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        for split in ("sources", *PANELS):
            train = split == "sources"
            items = training() if train else heldout(split)
            rows = []
            for j, batch in enumerate(pool.map(one, items, chunksize=6), 1):
                rows.extend(batch)
                if j % 600 == 0:
                    print(split, j, flush=True)
            ids, names, area, a, b = zip(*rows, strict=True)
            if train:
                extra = {"shapes": a, "refined": b}
            else:
                fields = controls(ids, names, area, a, b)
                if split != "extent":
                    with np.load(PRIOR / (split + ".npz")) as f:
                        np.testing.assert_array_equal(f["ids"], ids)
                        np.testing.assert_array_equal(f["names"], names)
                        np.testing.assert_array_equal(f["fields"][:, :2], fields[:, :2])
                extra = {"fields": fields, "methods": METHODS}
            np.savez_compressed(
                ROOT / (split + ".npz"), ids=ids, names=names, area=area, **extra
            )
            print(split, len(ids), sum(f < 1 / 16 for f in area), flush=True)


@lru_cache(maxsize=1)
def stored():
    with np.load(ROOT / "sources.npz") as f:
        return {
            (str(k), str(w)): (float(a), tuple(h), bits)
            for k, w, a, h, bits in zip(
                f["ids"], f["names"], f["area"], f["shapes"], f["refined"], strict=True
            )
        }


def mask(uid, w):
    a, shape, bits = stored()[uid, w]
    if a >= 1 / 16:
        return np.load(support(uid, w))
    raw = np.unpackbits(bits)[: np.prod(shape)].reshape(shape)
    return cv2.GaussianBlur(raw.astype("f"), (3, 3), 0.49)


if __name__ == "__main__":
    run()
