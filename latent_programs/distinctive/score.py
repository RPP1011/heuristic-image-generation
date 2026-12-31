"""Evaluate committed forecasts only. No polygon data enter observation scoring."""

import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from discovery.hidden import interval
from discovery.review import SET

from .attribution import evaluate, trace_ids
from .data import ROOT, SPLITS

COLUMNS = ["precision", "iou", "on_other", "unknown"]
METHODS = ["all", "generic", "exchanged", "distinctive"]
ASSIGN = ["whole", "patches", "combined", "exchanged"]


def matches(records):
    photo = defaultdict(list)
    for i, uid in enumerate(records["ids"]):
        photo[str(uid)].append(i)
    table = defaultdict(list)
    names = records["words"]
    beats = records["votes"].astype(float)
    actual, swap = records["actual"], records["swap"]
    for uid, rows in photo.items():
        for a, b in combinations(rows, 2):

            def margin(index, a=a, b=b):
                i, j = index[a], index[b]
                return (beats[a, i] - beats[a, j]) - (beats[b, i] - beats[b, j])

            gap = np.r_[margin(actual), margin(swap)[2]]
            assert np.isfinite(gap).all()
            value = (np.sign(gap) + 1) / 2
            table[uid].append([str(names[a]), str(names[b]), value.tolist()])
    return table


def assignments(table):
    out = {}
    for group, numbers in [
        ("all", {0, 1, 2}),
        ("original", {0}),
        ("any_lesson", {1, 2}),
        ("two_lessons", {2}),
    ]:
        means = []
        terms = set()
        pairs = 0
        for rows in table.values():
            exact = []
            for a, b, values in rows:
                if sum(w in SET["lessons"] for w in [a, b]) in numbers:
                    exact.append(values)
                    pairs += 1
                    terms.update([a, b])
            if exact:
                means.append(np.mean(exact, axis=0))
        item = {
            "pairs": pairs,
            "photos": len(means),
            "covered": sorted(terms),
            "missing_lessons": sorted(set(SET["lessons"]) - terms),
        }
        if means:
            x = np.stack(means)
            stats = interval(x)
            gain = interval(x[:, 2] - x[:, 3])
            item.update(
                mean=stats, over_exchange=gain, passed=stats[2][1] > 0.5 and gain[1] > 0
            )
        out[group] = item
    return out


def precision(w, m, available):
    yes = available.get(w)
    rivals = [v for k, v in available.items() if k != w]
    other = np.logical_or.reduce(rivals) if rivals else np.zeros_like(m)
    target = yes if yes is not None else np.zeros_like(m)
    overlap = int((m & target).sum())
    return [
        overlap / max(1, int(m.sum())),
        overlap / max(1, int((m | target).sum())),
        float((other & m & ~target).sum() / max(1, m.sum())),
        int(yes is None),
    ]


def rank(table):
    terms = {}
    for w, observations in sorted(table.items()):
        rows = list(observations.items())
        n = (len(rows) + 3) // 4
        groups = [rows] + [
            sorted(rows, key=lambda row, i=j: (-row[1][0][i], int(row[0])))[:n]
            for j in range(3)
        ]
        scores = [
            np.mean([data[1] for _, data in group], 0).tolist() for group in groups
        ]
        terms[w] = {
            "n": len(rows),
            "kept": n,
            "scores": scores,
            "top": [[k for k, _ in g] for g in groups[1:]],
        }
    matrix = np.array([t["scores"] for t in terms.values()])
    delta = interval(matrix[:, [-1]] - matrix[:, :-1])
    return {
        "terms": terms,
        "missing": sorted(set(SET["words"]) - terms.keys()),
        "mean": interval(matrix),
        "gain": delta,
        "passed": delta[1][0][1] > 0 and delta[2][0][1] > 0,
    }


def read(split):
    filename, method = SPLITS[split]
    with np.load(ROOT / (split + ".npz")) as f:
        records = {k: f[k] for k in f.files}
    with np.load(Path("run", split, filename + ".npz")) as f:
        for k, t in [("names", "words"), ("ids", "ids")]:
            np.testing.assert_array_equal(records[t], f[k])
        masks = np.unpackbits(
            f["fields"][:, f["methods"].tolist().index(method)], axis=-1
        ).astype(bool)
        np.testing.assert_array_equal(masks.any((1, 2)), records["valid"])
    return records, masks


def evaluate_queries(split, labels):
    records, masks = read(split)
    pairs = matches(records)
    proposals = defaultdict(dict)
    for uid, w, values, m in zip(
        records["ids"], records["words"], records["rank"], masks, strict=True
    ):
        if w in SET["words"]:
            proposals[str(w)][str(uid)] = [
                values.tolist(),
                precision(w, m, labels[uid]),
            ]
    out = rank(proposals)
    out.update(
        methods=METHODS,
        columns=COLUMNS,
        assignment_methods=ASSIGN,
        assignment=assignments(pairs),
        mentions=len(records["ids"]),
        images=len(set(records["ids"])),
        missing_mask=sum(r[1][3] for rows in proposals.values() for r in rows.values()),
        original_mentions=sum(map(len, proposals.values())),
    )
    (ROOT / (split + "-scores.json")).write_text(json.dumps(out, indent=1) + "\n")
    (ROOT / (split + "-units.json")).write_text(
        json.dumps({"proposals": proposals, "pairs": pairs}, separators=(",", ":"))
        + "\n"
    )
    print(
        split,
        len(proposals),
        np.array(out["mean"])[:, :, 0].round(4),
        np.array(out["gain"])[:, 0].round(4),
        flush=True,
    )
    for k, v in out["assignment"].items():
        if v["pairs"]:
            print(
                k,
                v["pairs"],
                np.array(v["mean"])[:, 0].round(4),
                v["passed"],
                flush=True,
            )


def run():
    from knowledge.grounding import masks

    maps = json.loads((ROOT / "maps.json").read_bytes())
    train = trace_ids(maps)
    all_ids = train.copy()
    for split in SPLITS:
        ids = set(map(int, read(split)[0]["ids"]))
        assert not all_ids & ids
        all_ids.update(ids)
    labels = defaultdict(dict)
    for uid, name, mask in masks(all_ids):
        labels[str(uid)][name] = mask
    for split in SPLITS:
        evaluate_queries(split, labels)
    evaluate(maps, labels)


if __name__ == "__main__":
    run()
