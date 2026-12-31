"""Which of the noisy observations has a gesture of its own?"""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import orjson

from contours.support import trace
from contours.timing import events
from contrastive.propose import training
from contrastive.scale.data import ROOT as ARCHIVE
from discovery.review import SET
from distinctive.features import describe
from recurrence.propose import support
from referents.data import CACHE as SPEECH

from .data import METHODS, PANELS, ROOT

NAMES = set(SET["words"])
COLS = [
    "coverage",
    "interior",
    "span",
    "fit",
    "early",
    "competitors",
    "shifted",
    "competition",
]


def strength(mask, ev, others):
    # Signed distance to the closest boundary, in image cells.
    dist = cv2.distanceTransform(np.pad(mask.astype("uint8"), 1), cv2.DIST_L2, 5)[
        1:-1, 1:-1
    ]
    radius = np.sqrt(mask.sum() / np.pi)

    def sample(e):
        xy, w = trace(e, "fit")
        return (xy * 32).clip(0, 31.999), w

    def points(x):
        return dist[tuple(x.astype(int).T[::-1])]

    xy, w = sample(ev)
    d = points(xy)
    coverage = w @ (d > 0)
    interior = w @ np.minimum(1, d / (1 + 0.32 * radius))
    center = w @ xy
    span = np.sqrt(w @ np.square(xy - center).sum(1))
    # The same pointer can stay still or draw a loop. Penalize a tiny sweep
    # in a large region, and a large sweep confined to very few cells.
    fit = np.exp(-0.70 * abs(np.log((span + 1.25) / (0.58 * radius + 1.25))))
    early = np.exp(-ev[3] / 11500)
    conflicts = np.zeros(2)
    n = 0
    for e in others:
        if e[0] == ev[0] or e[3:5] == ev[3:5]:
            continue
        x, m = sample(e)
        delay = abs(sum(ev[3:5]) - sum(e[3:5])) / 2
        certainty = np.clip((delay - 150) / 700, 0, 1)
        n += 1
        for i, loc in enumerate([(x + 16) % 32, x]):
            inside = m @ np.minimum(1, points(loc) / (1 + 0.18 * radius))
            conflicts[i] += certainty * (0.7 + 0.3 * np.exp(-delay / 7000)) * inside
    conflicts = 1 - np.exp(-1.5 * conflicts)
    own = 1.65 * coverage + 1.10 * interior + 1.18 * fit + 1.12 * early
    scores = [0, own, own - 2.25 * conflicts[0], own - 2.25 * conflicts[1]]
    return [coverage, interior, span, fit, early, n, *conflicts], scores


def one(item):
    cv2.setNumThreads(1)
    split, uid, pairs, rows = item
    if not split:
        rows = orjson.loads((SPEECH / "speech" / (uid + ".json")).read_bytes())
    else:
        rgb = cv2.imread(str(Path("cache", split, uid + ".png")))[:, :, ::-1].copy()
    obs = {e[0]: e for e in events(rows, NAMES | {w for w, _ in pairs})}
    rivals = [e for w, e in obs.items() if w in NAMES]
    result = []
    for w, bits in pairs:
        if not split:
            mask = (
                cv2.resize(
                    np.load(support(uid, w)), (32, 32), interpolation=cv2.INTER_AREA
                )
                >= 0.5
            )
            generic = 0.0
        else:
            mask = np.unpackbits(bits, axis=-1).astype(bool)
            sample = describe(rgb, mask)
            generic = sample[0] if sample else -10.0
        features, inc = strength(mask, obs[w], rivals)
        result.append((uid, w, features, np.array(inc) + generic))
    return result


def jobs(split):
    if split == "sources":
        yield from training()
        return
    speech = orjson.loads(Path("cache", split, "test.json").read_bytes())
    by = defaultdict(list)
    with np.load(ARCHIVE / (split + ".npz")) as f:
        for k, w, b in zip(f["ids"], f["names"], f["fields"][:, 0], strict=True):
            by[str(k)].append((str(w), b))
    for uid, entries in by.items():
        yield split, uid, entries, speech[uid]


def run():
    ROOT.mkdir(exist_ok=True, parents=True)
    seen = set()
    with ProcessPoolExecutor(max_workers=3) as pool:
        for split in ["sources", *PANELS]:
            rows = [
                r for batch in pool.map(one, jobs(split), chunksize=12) for r in batch
            ]
            ids, words, cues, scores = zip(*rows, strict=True)
            assert not seen.intersection(ids)
            seen.update(ids)
            assert np.isfinite(scores).all()
            np.savez_compressed(
                ROOT / (split + ".npz"),
                ids=ids,
                words=words,
                fields=COLS,
                cues=cues,
                scores=scores,
                methods=METHODS,
            )
            print(split, len(rows), np.sum(np.array(cues)[:, 5] > 0), flush=True)


if __name__ == "__main__":
    run()
