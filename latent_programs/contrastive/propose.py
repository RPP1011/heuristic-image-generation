"""Seal membership, competing terms and predicted extents before opening labels."""

import multiprocessing
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import orjson

from distinctive.data import SPLITS
from recurrence.data import ROOT as BASE
from recurrence.propose import read, support
from referents.data import CACHE as SOURCE

from .data import METHODS, PANELS, ROOT
from .reference import Bank
from .support import estimate, frame

BANK = None


def training():
    cases = defaultdict(list)
    for phase in ("fit", "lessons"):
        mentions = orjson.loads((BASE / (phase + "-scores.json")).read_bytes())
        for w, d in mentions.items():
            for uid in d:
                cases[uid].append((w, None))
    for uid in sorted(cases):
        yield None, uid, cases[uid], None


def heldout(split):
    filename, method = SPLITS[split]
    with np.load(Path("run", split, filename + ".npz")) as f:
        fields = f["fields"][:, f["methods"].tolist().index(method)]
        cases = defaultdict(list)
        for uid, w, b in zip(f["ids"], f["names"], fields, strict=True):
            cases[str(uid)].append((str(w), b))
    rows = orjson.loads(Path("cache", split, "test.json").read_bytes())
    assert not set(rows) & BANK.tokens.keys()
    for uid, pairs in cases.items():
        yield split, uid, pairs, rows[uid]


def evaluate(item):
    cv2.setNumThreads(1)
    split, uid, pairs, rows = item
    if split is None:
        image = read(uid, True)
        rows = orjson.loads((SOURCE / "speech" / (uid + ".json")).read_bytes())
    else:
        image = cv2.imread(str(Path("cache", split, uid + ".png")))[:, :, ::-1].copy()
    h, b = image.shape[:2]
    gestures = BANK.gestures(rows, {w for w, _ in pairs})
    data = frame(image)
    result = []
    for word, before in pairs:
        info, positive, negative = BANK.query(uid, word, gestures)
        other = gestures[info["rival"]][0] if info["rival"] else None
        if split is None:
            seed = np.load(support(uid, word))
        else:
            seed = cv2.resize(np.unpackbits(before, axis=-1).astype("f"), (b, h))
        out = estimate(
            data,
            seed,
            gestures[word][0],
            other,
            positive,
            negative,
            train=split is None,
        )
        if split is None:
            # Store exactly the refined masks used to build the new poses.
            masks = np.packbits(out.reshape(2, -1), axis=-1)
            result.append(
                (
                    uid,
                    word,
                    info,
                    (h, b),
                    np.pad(masks, ((0, 0), (0, 2048 - masks.shape[1]))),
                )
            )
        else:
            masks, heat = out
            fields = np.concatenate([before[None], np.packbits(masks, axis=-1)])
            result.append((uid, word, info, heat, fields))
    return result


def run(split):
    global BANK
    BANK = Bank()
    train = split == "sources"
    results = []
    jobs = training() if train else heldout(split)
    with ProcessPoolExecutor(
        max_workers=3, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        for j, rows in enumerate(pool.map(evaluate, jobs, chunksize=5), 1):
            results.extend(rows)
            if j % 300 == 0:
                print(split, j, len(results), flush=True)
    ids, names, meta, extra, fields = zip(*results, strict=True)
    assert len(set(zip(ids, names, strict=True))) == len(ids)
    arrays = (
        {"shapes": extra, "methods": METHODS[2::2]}
        if train
        else {"heat": extra, "methods": METHODS}
    )
    np.savez_compressed(
        ROOT / (split + ".npz"), ids=ids, names=names, fields=fields, **arrays
    )
    records = [[k, w, m] for k, w, m in zip(ids, names, meta, strict=True)]
    (ROOT / (split + "-pools.json")).write_bytes(orjson.dumps(records) + b"\n")
    print(
        split,
        len(ids),
        sum(m["eligible"] for m in meta),
        sum(m["rival"] is None for m in meta),
        flush=True,
    )


@lru_cache(maxsize=1)
def masks():
    with np.load(ROOT / "sources.npz") as f:
        assert f["methods"].tolist() == ["all", "conditioned"]
        return {
            (str(k), str(w)): (tuple(shape), bits)
            for k, w, shape, bits in zip(
                f["ids"], f["names"], f["shapes"], f["fields"], strict=True
            )
        }


def mask(uid, word, i):
    shape, bits = masks()[uid, word]
    raw = np.unpackbits(bits[i])[: np.prod(shape)].reshape(shape)
    return cv2.GaussianBlur(raw.astype("f"), (3, 3), 0.49)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("sources", *PANELS))
    run(parser.parse_args().split)
