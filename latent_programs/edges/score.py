"""Join evaluation labels to the archived fields and pose samples only."""

import json
from collections import defaultdict

import numpy as np
import orjson

from contours.score import measure
from contrastive.data import CACHE as PARENT_CACHE
from contrastive.data import ROOT as PARENT
from distinctive.attribution import read as trace
from distinctive.attribution import report as attribution
from distinctive.attribution import trace_ids
from extent.score import FIELDS
from reach.propose import PANELS
from reach.propose import ROOT as MEMORY
from recurrence.score import auc
from seams.distractors import compare
from seams.score import boundary_f1, summarize

from .data import GROUPS, METHODS, ROOT
from .propose import evidence, signed


def compare_edges(mask, raw, target):
    bands = np.abs(signed(mask)) <= 4
    fields = evidence(mask, raw)
    index = np.arange(mask.size).reshape(mask.shape)
    links = np.concatenate(
        [
            np.stack([index[:, :-1], index[:, 1:]], -1).reshape(-1, 2),
            np.stack([index[:-1], index[1:]], -1).reshape(-1, 2),
        ]
    )
    a, b = links[bands.ravel()[links].all(1)].T
    old = mask.ravel()[a] != mask.ravel()[b]
    truth = target.ravel()[a].astype(int) - target.ravel()[b].astype(int)
    change = truth != 0
    delta = (
        fields.reshape(len(fields), -1)[:, a] - fields.reshape(len(fields), -1)[:, b]
    )

    def evaluate(keep):
        hit = keep & change
        miss = keep & ~change
        if not hit.any():
            return None
        score = (np.sign(delta[:, hit]) * truth[hit] + 1).mean(1) / 2
        detection = None
        if miss.any():
            detection = [auc(abs(value), hit, miss) for value in delta]
        return [int(hit.sum()), int(miss.sum()), score.tolist(), detection]

    return [evaluate(np.ones_like(old)), evaluate(~old)]


def report(records):
    groups = defaultdict(list)
    edge = defaultdict(list)
    for uid, w, n, targets, values in records:
        row = (uid, w, values)
        groups["all"].append(row)
        groups["small" if n < 64 else "medium" if n < 256 else "large"].append(row)
        for key, results in zip(("all", "missed"), targets, strict=True):
            if results is None:
                continue
            for j, col in enumerate(("direction", "crossing")):
                if results[2 + j] is not None:
                    edge[key + "_" + col].append(
                        (uid, w, [[v] for v in results[2 + j]])
                    )
    regions = {k: summarize(rows, METHODS) for k, rows in groups.items()}
    tests = {k: summarize(rows, METHODS[1:]) for k, rows in edge.items()}
    gains = regions["all"]["delta"]
    return {
        "methods": METHODS,
        "columns": FIELDS,
        "regions": regions,
        "edges": tests,
        "direction": all(
            tests["missed_direction"]["delta"][k][0][1] > 0
            for k in ["local", "exchange"]
        ),
        "localization": all(gains[k][0][1] > 0 for k in METHODS[:-1])
        and gains["previous"][6][0] <= 0,
    }


def score(split, labels):
    with np.load(ROOT / (split + ".npz")) as f:
        assert f["methods"].tolist() == METHODS
        entries = list(zip(f["ids"], f["names"], strict=True))
        fields = np.unpackbits(f["fields"], axis=-1).astype(bool)
    with np.load(MEMORY / (split + ".npz")) as f:
        raw = f["evidence"]
        assert entries == list(zip(f["ids"], f["names"], strict=True))
    rows = []
    for (uid, w), region, response in zip(entries, fields, raw, strict=True):
        available = labels[uid]
        if w not in available:
            continue
        yes = available[w]
        others = [m for word, m in available.items() if word != w]
        ext = np.stack([compare(r, yes, others) for r in region])
        values = np.column_stack(
            [
                measure(yes, region),
                boundary_f1(yes, region),
                ext[:, 1:],
                abs(ext[:, -1]),
            ]
        )
        np.testing.assert_array_equal(values[:, 0], ext[:, 0])

        rows.append(
            [
                str(uid),
                str(w),
                int(yes.sum()),
                compare_edges(region[0], response, yes),
                values.tolist(),
            ]
        )
    out = report(rows)
    out.update(
        events=len(entries),
        photos=len({k for k, _ in entries}),
        terms=len({w for _, w in entries}),
        missing=len(entries) - len(rows),
        added=(fields & ~fields[:, [0]]).sum((0, 2, 3)).tolist(),
        removed=(~fields & fields[:, [0]]).sum((0, 2, 3)).tolist(),
        empty=(~fields.any((2, 3))).sum(0).tolist(),
        changed=(fields != fields[:, [0]]).any((2, 3)).sum(0).tolist(),
    )
    (ROOT / (split + "-matches.json")).write_bytes(orjson.dumps(rows) + b"\n")
    (ROOT / (split + "-scores.json")).write_text(json.dumps(out, indent=1) + "\n")
    print(
        split,
        len(rows),
        out["direction"],
        out["localization"],
        np.array(list(out["regions"]["all"]["all"].values()))[:, 0, 0].round(5),
        flush=True,
    )


def run():
    from knowledge.grounding import masks

    maps = orjson.loads((ROOT / "maps.json").read_bytes())
    ids = trace_ids(maps)
    training = orjson.loads((PARENT / "index.json").read_bytes())
    seen = set(training["fit"]["records"]) | set(training["lessons"]["records"])
    assert set(map(str, ids)) <= seen
    for split in PANELS:
        with np.load(ROOT / (split + ".npz")) as f:
            panel = set(f["ids"])
        assert not seen & panel
        seen.update(panel)
        ids.update(map(int, panel))
    labels = defaultdict(dict)
    for uid, w, truth in masks(ids):
        labels[str(uid)][w] = truth
    for split in PANELS:
        score(split, labels)
    records = trace(maps, labels, cache=PARENT_CACHE)
    assert len(records) == 64
    out = attribution(records, maps, methods=GROUPS)
    (ROOT / "evaluation.json").write_bytes(orjson.dumps(records) + b"\n")
    (ROOT / "attribution.json").write_text(json.dumps(out, indent=1) + "\n")
    for k, v in out["poses"].items():
        print(k, np.array(v["means"])[8:10].round(5))


if __name__ == "__main__":
    run()
