"""Freeze evidence and interventions with no assessment data in the process."""

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import orjson

from consensus.evidence import jobs
from consensus.focus import topicality
from contrastive.reference import Bank
from discovery.review import SET
from recurrence.propose import read, support
from referents.data import CACHE as SPEECH

from .data import METHODS, PANELS, ROOT
from .partition import (
    SCALE,
    compete,
    competing,
    diffuse,
    operator,
    response,
    seed,
    shrink,
    withdraw,
)

BANK = None


def grid(m):
    return cv2.resize(m, (32, 32), interpolation=cv2.INTER_AREA) >= 0.5


def one(job):
    split, uid, pairs, rows = job
    if not split:
        rgb = read(uid, True)
        rows = orjson.loads((SPEECH / "speech" / (uid + ".json")).read_bytes())
    else:
        assert uid not in BANK.tokens
        rgb = cv2.imread(str(Path("cache", split, uid + ".png")))[:, :, ::-1].copy()
    requested = {w for w, _ in pairs}
    seen = BANK.gestures(rows, requested)
    contests = {w: competing(w, seen) for w in requested}
    words = sorted(requested | {v for items in contests.values() for _, v, _ in items})
    seeds = np.stack([seed(seen[w][0]) for w in words])
    raw = diffuse(
        operator(rgb), np.concatenate([seeds, np.roll(seeds, (16, 16), axis=(1, 2))])
    )
    correct, wrong = np.split(raw, 2)
    signals = response(BANK, uid, words, rgb)
    out = []
    for w, bits in pairs:
        if not split:
            m = np.load(support(uid, w))
            inside = grid(m)
        else:
            inside = np.unpackbits(bits, axis=-1).astype(bool)
        others = contests[w]
        names = [w, *[x[1] for x in others]]
        ix = [words.index(name) for name in names]
        auth = np.array([1.0, *[x[2] for x in others]])
        fields, claims = compete(inside, correct[ix], wrong[ix], signals[ix], auth)
        drop = withdraw(inside, fields[-1], len(others))
        selected = grid(shrink(m, drop)) if not split else inside & ~drop
        # Retain original integer logits. Undefined tail members are padded.
        surface = np.packbits(np.stack([inside, selected, drop]), axis=-1)
        amount = drop.sum() / max(1, inside.sum())
        score = topicality(rows, w)
        out.append(
            (
                uid,
                w,
                names + [""] * (7 - len(names)),
                np.pad(auth, (0, 7 - len(auth))),
                surface,
                fields,
                np.pad(claims, ((0, 7 - len(names)), (0, 0), (0, 0))),
                [score, amount],
            )
        )
    return out


@lru_cache(maxsize=1)
def removed():
    with np.load(ROOT / "sources.npz") as f:
        return {
            (uid, w): m
            for uid, w, m in zip(
                f["ids"],
                f["words"],
                np.unpackbits(f["masks"][:, 2], axis=-1).astype(bool),
                strict=True,
            )
        }


def proposal(uid, w):
    return shrink(np.load(support(uid, w)), removed()[uid, w])


def run():
    global BANK
    cv2.setNumThreads(1)
    ROOT.mkdir(exist_ok=True, parents=True)
    BANK = Bank()
    assert not BANK.vocabulary.intersection(SET["lessons"])
    seen = set()
    with ProcessPoolExecutor(3, mp_context=multiprocessing.get_context("fork")) as pool:
        for panel in ["sources", *PANELS]:
            out = []
            for i, batch in enumerate(pool.map(one, jobs(panel), chunksize=8)):
                out.extend(batch)
                if (i + 1) % 500 == 0:
                    print(panel, i + 1, len(out), flush=True)
            ids, words, terms, auth, masks, scores, claims, features = zip(
                *out, strict=True
            )
            assert not seen.intersection(ids)
            seen.update(ids)
            np.savez_compressed(
                ROOT / (panel + ".npz"),
                ids=ids,
                words=words,
                terms=terms,
                authority=auth,
                masks=masks,
                scores=scores,
                claims=claims,
                cues=features,
                scale=SCALE,
                methods=METHODS,
            )
            print(panel, "frozen", len(out), flush=True)
            del out, ids, words, terms, auth, masks, scores, claims, features


if __name__ == "__main__":
    run()
