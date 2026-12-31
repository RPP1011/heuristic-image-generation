"""Index per-photo color histograms under spoken words with frozen pointer timing."""

import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import orjson

from contours.support import trace
from contours.timing import events
from discovery.review import SET
from quality.data import CACHE as PHOTOS
from reach.propose import ROOT as TEST

from .data import PANELS, ROOT, WORDS

BINS = 17
Q = 4096
NOUNS = SET["words"] + list(SET["lessons"])
KEEP = set(WORDS) | {"gray"}


def histogram(lab, event, offset):
    xy, w = trace(event, "fit")
    counts = np.zeros(BINS**3, "f")
    # Give the central sample extra weight, and integrate a small neighborhood.
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            coord = ((xy + offset) * 64).astype(int) + [dx, dy]
            x, y = (coord % 64).T
            bins = (lab[y, x].astype(int) + 8) // 16
            np.add.at(
                counts,
                np.ravel_multi_index(bins.T, (BINS,) * 3),
                w * (2 - abs(dx)) * (2 - abs(dy)),
            )
    return np.rint(counts * Q / counts.sum()).astype("uint16")


def one(job):
    cv2.setNumThreads(1)
    split, uid, rows = job
    seq = {
        w
        for utterance, _ in rows
        for t, _, _ in utterance
        for w in re.findall("[a-z]{2,}", t)
    }
    if not seq & KEEP:
        return []
    terms = {}
    for ev in events(rows, KEEP):
        w = "grey" if ev[0] == "gray" else ev[0]
        if w not in terms or ev[1] > terms[w][1]:
            terms[w] = ev
    if not terms:
        return []
    path = (
        PHOTOS / (uid + ".jpg")
        if split == "fit"
        else Path("cache", split, uid + ".png")
    )
    im = cv2.imread(str(path))
    assert im is not None
    lab = cv2.cvtColor(
        cv2.resize(im, (64, 64), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB
    )
    return [
        (
            uid,
            WORDS.index(w),
            ev[3:5],
            [noun in seq for noun in NOUNS],
            np.stack([histogram(lab, ev, 0), histogram(lab, ev, 0.5)]),
        )
        for w, ev in sorted(terms.items())
    ]


def run():
    ROOT.mkdir(exist_ok=True, parents=True)
    seen = {k for ids in SET["lessons"].values() for k in ids}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for split in ("fit", *PANELS):
            cache = "contours" if split == "fit" else split
            speech = orjson.loads(
                Path(
                    "cache", cache, "fit.json" if split == "fit" else "test.json"
                ).read_bytes()
            )
            if split == "fit":
                keys = set(SET["train"])
                assert set(speech) == keys
            else:
                with np.load(TEST / (split + ".npz")) as f:
                    keys = set(f["ids"].tolist())
            assert not keys & seen and keys <= speech.keys()
            seen.update(keys)
            jobs = [(split, uid, speech[uid]) for uid in sorted(keys)]
            rows = [r for batch in pool.map(one, jobs, chunksize=16) for r in batch]
            ids, terms, timing, nouns, hists = zip(*rows, strict=True)
            print(
                split,
                len(keys),
                len(set(ids)),
                len(rows),
                np.bincount(terms),
                flush=True,
            )
            np.savez_compressed(
                ROOT / (split + ".npz"),
                ids=ids,
                terms=terms,
                timing=timing,
                noun_present=nouns,
                hist=hists,
                nouns=NOUNS,
                words=WORDS,
                all_ids=sorted(keys),
            )
            del jobs, rows, hists, speech


if __name__ == "__main__":
    run()
