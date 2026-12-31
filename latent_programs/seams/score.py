"""Compare all frozen predictions and report failures of the original partition."""

import json
from collections import defaultdict

import cv2
import numpy as np

from contours.score import measure
from discovery.hidden import interval
from knowledge.grounding import masks

from .data import OUT

COLUMNS = ["iou", "precision", "recall", "center", "boundary_f1"]


def boundary_f1(truth, pred):
    k = np.ones((3, 3), "uint8")

    def inner(x):
        a = x.astype("uint8")
        b = a - cv2.erode(a, k, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        return b, cv2.dilate(b, k)

    ref, expand = inner(truth)
    values = []
    for mask in pred:
        cur, band = inner(mask)
        p = (cur & expand).sum() / max(1, cur.sum())
        r = (ref & band).sum() / max(1, ref.sum())
        values.append(2 * p * r / max(p + r, 1e-9))
    return np.array(values)


def summarize(rows, methods):
    by_image = defaultdict(list)
    for uid, w, vals in rows:
        by_image[uid].append(vals)
    means = np.stack([np.mean(x, axis=0) for x in by_image.values()])
    return {
        "photos": len(means),
        "pairs": len(rows),
        "words": len({w for _, w, _ in rows}),
        "all": dict(zip(methods, interval(means), strict=True)),
        "delta": dict(zip(methods, interval(means[:, [-1]] - means), strict=True)),
    }


def score():
    data = np.load(OUT / "proposals.npz")
    index = {
        (int(i), str(w)): j
        for j, (i, w) in enumerate(zip(data["ids"], data["names"], strict=True))
    }
    assert len(index) == len(data["ids"])
    methods = data["methods"].tolist()
    pred = np.unpackbits(data["fields"], axis=-1).astype(bool)
    rows = []
    for uid, w, truth in masks({k for k, _ in index}):
        i = index.get((uid, w))
        if i is None:
            continue
        vals = np.column_stack([measure(truth, pred[i]), boundary_f1(truth, pred[i])])
        rows.append([uid, w, vals.tolist()])
    out = {
        "columns": COLUMNS,
        "methods": methods,
        "proposed": len(index),
        "fallback_proposed": int(data["fallback"].sum()),
    }
    for name, subset in [
        ("all", rows),
        ("fallback", [row for row in rows if data["fallback"][index[row[0], row[1]]]]),
    ]:
        d = out[name] = summarize(subset, methods)
        print(name, d["photos"], d["pairs"], d["words"])
        for k in methods:
            print(
                k,
                np.asarray(d["all"][k])[:, 0].round(5),
                np.array(d["delta"][k])[[0, 4]].round(5),
                flush=True,
            )
    (OUT / "matches.json").write_text(json.dumps(rows, separators=(",", ":")) + "\n")
    (OUT / "localization.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    score()
