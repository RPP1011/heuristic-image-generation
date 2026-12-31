"""Match held-out color names to RGB under two query gestures, exchanging both names for controls."""

from collections import defaultdict
from itertools import combinations

import numpy as np
import orjson

from discovery.hidden import interval

from .data import PANELS, ROOT, WORDS

METHODS = ["cyclic", "displaced", "word"]


def comparisons(ids, terms, times, hists, vote):
    by = defaultdict(list)
    for i, k in enumerate(ids):
        by[str(k)].append(i)
    hist = np.int64(hists)
    x = hist @ vote.T
    total = 0
    rows = []
    for k, indices in by.items():
        for i, j in combinations(indices, 2):
            total += 1
            if np.array_equal(times[i], times[j]):
                continue
            a, b = int(terms[i]), int(terms[j])
            assert a != b

            def margin(offset, channel, i=i, j=j, a=a, b=b):
                aa, bb = (a + offset) % len(WORDS), (b + offset) % len(WORDS)
                return int(
                    x[i, channel, aa]
                    + x[j, channel, bb]
                    - x[i, channel, bb]
                    - x[j, channel, aa]
                )

            rows.append([k, a, b, [margin(1, 0), margin(0, 1), margin(0, 0)]])
    return rows, total


def summary(rows):
    by = defaultdict(list)
    words = defaultdict(list)
    for k, a, b, d in rows:
        hits = (1 + np.sign(d)) / 2
        by[k].append(hits)
        words[WORDS[a]].append(hits)
        words[WORDS[b]].append(hits)
    values = np.stack([np.mean(v, axis=0) for v in by.values()])
    deltas = interval(np.stack([values[:, 2] - values[:, i] for i in (0, 1)], axis=1))
    result = interval(values)
    return {
        "photos": len(by),
        "comparisons": len(rows),
        "methods": dict(zip(METHODS, result, strict=True)),
        "delta": dict(zip(METHODS[:-1], deltas, strict=True)),
        "by_word": {
            w: {
                "pairs": len(words[w]),
                "means": np.mean(words[w], axis=0).tolist() if words[w] else None,
            }
            for w in WORDS
        },
        "passed": bool(result[-1][1] > 0.5 and all(lo > 0 for _, lo, _ in deltas)),
    }


def run():
    with np.load(ROOT / "lookup.npz") as ref:
        vote = ref["vote"]
    for s in PANELS:
        with np.load(ROOT / (s + ".npz")) as f:
            rows, n = comparisons(f["ids"], f["terms"], f["timing"], f["hist"], vote)
            d = summary(rows)
            d.update(
                candidates=n,
                same_timing=n - len(rows),
                mentions=len(f["ids"]),
                represented=len(set(f["ids"])),
                total_photos=len(f["all_ids"]),
            )
        print(
            s,
            d["photos"],
            d["comparisons"],
            d["passed"],
            np.array(list(d["methods"].values())).round(5),
            flush=True,
        )
        (ROOT / (s + "-matches.json")).write_bytes(orjson.dumps(rows) + b"\n")
        (ROOT / (s + "-scores.json")).write_bytes(
            orjson.dumps(d, option=orjson.OPT_INDENT_2) + b"\n"
        )


if __name__ == "__main__":
    run()
