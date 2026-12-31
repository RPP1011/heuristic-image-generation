"""Join sealed patch evidence and area-matched additions to the annotation masks."""

from collections import defaultdict

import numpy as np
import orjson

from contrastive.limits import candidates
from discovery.hidden import interval

from .propose import METHODS, PANELS, ROOT, distance

COLUMNS = [
    "iou",
    "recall",
    "precision",
    "target_in_additions",
    "rival_in_additions",
    "beyond_recovered",
    "added_cells",
]
COMPARISONS = [
    ("word", None),
    ("word", "exchange"),
    ("local_word", "local"),
    ("local_word", "local_exchange"),
]


def ranking(evidence, yes, no, band):
    """Rank within integer bands. Count ties with half weight and each pair once."""
    y = band[yes].astype("i8")
    n = band[no].astype("i8")
    if not y.size or not n.size:
        return None
    counts = np.bincount(n, minlength=int(max(y.max(), n.max())) + 1)
    denom = int(counts[y].sum())
    if not denom:
        return None
    # Integer stride exceeds the full range of signed short evidence.
    offset = int((counts.cumsum() - counts)[y].sum())
    result = []
    for row in evidence:
        a = row[yes] + 65536 * y
        b = np.sort(row[no] + 65536 * n)
        wins = (
            int(
                b.searchsorted(a, side="left").sum()
                + b.searchsorted(a, side="right").sum()
            )
            - 2 * offset
        )
        assert 0 <= wins <= 2 * denom
        result.append(wins / (2 * denom))
    return [denom, result]


def measure(before, additions, target, rival, outside):
    old = before[None]
    mask = old | additions
    hit = (mask & target).sum((1, 2))
    extra = np.maximum(1, additions.sum((1, 2)))
    return np.stack(
        [
            hit / (mask | target).sum((1, 2)),
            hit / target.sum(),
            hit / np.maximum(1, mask.sum((1, 2))),
            (target & additions).sum((1, 2)) / extra,
            (rival & additions).sum((1, 2)) / extra,
            (target & outside & additions).sum((1, 2))
            / max(1, int((target & outside).sum())),
            additions.sum((1, 2)),
        ],
        axis=1,
    ).tolist()


def photos(rows):
    table = defaultdict(list)
    for k, x in rows:
        table[k].append(x)
    return np.stack([np.mean(v, axis=0) for v in table.values()])


def rank_summary(rows, j):
    eligible = [(r[0], r[j][1]) for r in rows if r[j] is not None]
    means = photos(eligible)
    lookup = {k: means[:, i] for i, k in enumerate(METHODS)}
    lookup[None] = 0.5
    delta = {
        a + "-" + (b or "chance"): interval(lookup[a] - lookup[b])
        for a, b in COMPARISONS
    }
    return {
        "photos": len(means),
        "queries": len(eligible),
        "pairs": sum(r[j][0] for r in rows if r[j]),
        "methods": dict(zip(METHODS, interval(means), strict=True)),
        "delta": delta,
        "passed": all(row[1] > 0 for row in delta.values()),
    }


def coverage(rows):
    means = photos((r[0], r[5]) for r in rows)
    names = ["previous", *METHODS]
    diffs = dict(zip(names[:-1], interval(means[:, [-1]] - means[:, :-1]), strict=True))
    return {
        "photos": len(means),
        "queries": len(rows),
        "methods": dict(zip(names, interval(means), strict=True)),
        "delta": diffs,
        "passed": all(row[0][1] > 0 for row in diffs.values())
        and diffs["local"][4][0] <= 0,
    }


def summarize(rows):
    rank = rank_summary(rows, 3)
    groups = {
        "all": rows,
        "small": [r for r in rows if r[2] < 64],
        "medium": [r for r in rows if 64 <= r[2] < 256],
        "large": [r for r in rows if r[2] >= 256],
    }
    added = {k: coverage(data) for k, data in groups.items()}
    return {
        "columns": COLUMNS,
        "distance_bands": rank,
        "unrestricted": rank_summary(rows, 4),
        "no_missing_target": sum(r[6] == 0 for r in rows),
        "no_negative_cells": sum(r[7] == 0 for r in rows),
        "coverage": added,
        "passed": rank["passed"] and added["all"]["passed"],
    }


def score(split, labels):
    keys, panels = candidates(split)
    stored = panels["extended"][1]
    rows = []
    with np.load(ROOT / (split + ".npz")) as f:
        assert f["methods"].tolist() == METHODS
        assert keys == list(zip(f["ids"], f["names"], strict=True))
        add = np.unpackbits(f["added"], axis=-1).astype(bool)
        scores = f["evidence"]
    for (k, w), variants, flags, response in zip(
        keys, stored, add, scores, strict=True
    ):
        masks = labels[k]
        if w not in masks:
            continue
        target = masks[w]
        rival = np.zeros_like(target)
        for name, v in masks.items():
            if name != w:
                rival |= v
        rival &= ~target
        old = variants[0]
        d = distance(old)
        values = np.concatenate([np.rint(-d[None] / 46 * 15000).astype("i2"), response])
        outside = ~variants.any(0)
        yes = outside & target
        no = outside & ~target
        within = ranking(values, yes, no, d.astype("i4"))
        full = ranking(values, yes, no, np.zeros_like(old, dtype="i4"))
        addition = np.concatenate([np.zeros_like(flags[:1]), flags])
        result = measure(old, addition, target, rival, outside)
        rows.append(
            [
                k,
                w,
                int(target.sum()),
                within,
                full,
                result,
                int(yes.sum()),
                int(no.sum()),
            ]
        )
    result = summarize(rows)
    result.update(
        queries=len(keys),
        unmatched=len(keys) - len(rows),
        photos=len({k for k, w in keys}),
    )
    (ROOT / (split + "-matches.json")).write_bytes(orjson.dumps(rows) + b"\n")
    (ROOT / (split + "-scores.json")).write_bytes(
        orjson.dumps(result, option=orjson.OPT_INDENT_2) + b"\n"
    )
    print(split, len(rows), result["passed"], flush=True)
    print(
        np.array(list(result["distance_bands"]["methods"].values()))[:, 0].round(5),
        flush=True,
    )
    print(
        np.array(list(result["coverage"]["all"]["methods"].values()))[:, 0, 0].round(5),
        flush=True,
    )


def run():
    from knowledge.grounding import masks

    ids = set()
    for split in PANELS:
        with np.load(ROOT / (split + ".npz")) as f:
            ids.update(map(int, f["ids"]))
    labels = defaultdict(dict)
    for k, w, y in masks(ids):
        labels[str(k)][w] = y
    for split in PANELS:
        score(split, labels)


if __name__ == "__main__":
    run()
