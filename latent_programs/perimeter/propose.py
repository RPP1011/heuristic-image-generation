"""Freeze inferred outlines, registration roles and no ground truth."""

import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import cv2
import numpy as np

from claims.data import ROOT as OLD
from claims.propose import proposal, removed
from discovery.review import SET
from recurrence.propose import read

from .data import ROOT, SUPPORTS
from .outline import propose, query


@lru_cache(1)
def signals():
    removed()
    with np.load(OLD / "sources.npz") as f:
        assert int(f["scale"]) == 16
        return {
            (uid, w): (v[0], s[-1])
            for uid, w, v, s in zip(
                f["ids"], f["words"], f["claims"], f["scores"], strict=True
            )
        }


def term(item):
    cv2.setNumThreads(1)
    w, rows = item

    @lru_cache(None)
    def source(uid):
        return query(read(uid, True), proposal(uid, w), *signals()[uid, w])

    result = []
    for record in rows:
        ids = record["sources"]
        flips = record["mirror"]
        entries = propose([source(i) for i in ids], flips)
        rank = np.array([x[-1] for x in entries])
        leader = int(np.argmax(rank + [0.13, 0, 0]))
        result.append((entries, leader))
    return w, result


def run():
    ROOT.mkdir(exist_ok=True)
    signals()
    for phase in ("base", "lessons"):
        groups = json.loads((OLD / (phase + "-sources.json")).read_text())
        meta = {}
        values = []
        with ProcessPoolExecutor(
            3, mp_context=multiprocessing.get_context("fork")
        ) as pool:
            for w, items in pool.map(term, groups.items()):
                rows = []
                allowed = set(SET["train"] if phase == "base" else SET["lessons"][w])
                for (entries, leader), record in zip(items, groups[w], strict=True):
                    assert (
                        len(set(record["sources"])) == 3
                        and set(record["sources"]) <= allowed
                    )
                    data = {k: record[k] for k in ["sources", "mirror"]}
                    data.update(leader=leader, frames=[])
                    for masks, fallback, features, score in entries:
                        bits = np.packbits(masks.reshape(4, -1), axis=1)
                        data["frames"].append(
                            {
                                "shape": list(masks.shape[1:]),
                                "index": len(values),
                                "fallback": fallback,
                                "features": features,
                                "score": score,
                            }
                        )
                        values.append(np.pad(bits, ((0, 0), (0, 2048 - bits.shape[1]))))
                    rows.append(data)
                meta[w] = rows
        np.savez_compressed(
            ROOT / (phase + "-masks.npz"), values=values, methods=SUPPORTS
        )
        (ROOT / (phase + "-queries.json")).write_text(json.dumps(meta, indent=1) + "\n")
        print(phase, len(values), flush=True)


if __name__ == "__main__":
    run()
