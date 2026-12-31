"""Join evaluation labels to the archived fields and pose samples only."""

import json
from collections import defaultdict

import numpy as np
import orjson

from contours.score import measure
from distinctive.attribution import read as trace
from distinctive.attribution import report as attribution
from distinctive.attribution import trace_ids
from extent.score import FIELDS
from seams.distractors import compare
from seams.score import boundary_f1, summarize

from .data import GROUPS, METHODS, PANELS, PARENT, PARENT_CACHE, ROOT


def report(records):
    groups = defaultdict(list)
    for uid, w, area, active, scores in records:
        row = (uid, w, scores)
        groups["all"].append(row)
        groups["small" if area < 64 else "medium" if area < 256 else "large"].append(
            row
        )
        if active:
            groups["refined"].append(row)
    regions = {k: summarize(rows, METHODS) for k, rows in groups.items()}
    gains = regions["all"]["delta"]
    active = sum(on for _, _, _, on, _ in records)
    small = sum(area < 64 for _, _, area, _, _ in records)
    both = sum(area < 64 and on for _, _, area, on, _ in records)
    return {
        "methods": METHODS,
        "columns": FIELDS,
        "regions": regions,
        "small_objects": small,
        "active_matches": active,
        "small_and_active": both,
        "small_precision": both / max(1, active),
        "small_recall": both / max(1, small),
        "localization": all(gains[k][0][1] > 0 for k in METHODS[:-1])
        and gains["previous"][6][0] <= 0,
    }


def score(split, labels):
    with np.load(ROOT / (split + ".npz")) as f:
        assert f["methods"].tolist() == METHODS
        entries = list(zip(f["ids"], f["names"], strict=True))
        fields = np.unpackbits(f["fields"], axis=-1).astype(bool)
        flags = f["area"] < 1 / 16
    rows = []
    for (uid, w), region, flag in zip(entries, fields, flags, strict=True):
        assert np.array_equal(region[-1], region[int(flag)])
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

        rows.append([str(uid), str(w), int(yes.sum()), bool(flag), values.tolist()])
    out = report(rows)
    out.update(
        events=len(entries),
        photos=len({k for k, _ in entries}),
        terms=len({w for _, w in entries}),
        missing=len(entries) - len(rows),
        activated=int(flags.sum()),
        empty=(~fields.any((2, 3))).sum(0).tolist(),
        changed=(fields != fields[:, [0]]).any((2, 3)).sum(0).tolist(),
    )
    (ROOT / (split + "-matches.json")).write_bytes(orjson.dumps(rows) + b"\n")
    (ROOT / (split + "-scores.json")).write_text(json.dumps(out, indent=1) + "\n")
    print(
        split,
        len(rows),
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
