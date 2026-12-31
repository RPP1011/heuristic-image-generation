"""All test annotations and the join on names stay on the evaluation side."""

import json
from collections import Counter, defaultdict

import numpy as np

from discovery.hidden import interval
from knowledge.grounding import masks

from .stage import OUT


def measure(truth, pred):
    area = pred.sum((1, 2))
    overlap = (pred & truth).sum((1, 2))
    iy, ix = np.indices(truth.shape)

    def center(axes):
        return np.rint((axes * pred).sum((1, 2)) / np.maximum(1, area)).astype(int)

    return np.stack(
        [
            overlap / (area + truth.sum() - overlap),
            overlap / np.maximum(area, 1),
            overlap / truth.sum(),
            truth[center(iy), center(ix)] & (area > 0),
        ],
        1,
    )


def main(out=OUT):
    data = np.load(out / "proposals.npz")
    tags = [(int(i), str(w)) for i, w in zip(data["ids"], data["names"], strict=True)]
    indices = {x: i for i, x in enumerate(tags)}
    assert len(indices) == len(tags)
    pred = np.unpackbits(data["fields"], axis=-1).astype(bool)
    by_image = defaultdict(list)
    by_term = defaultdict(list)
    methods = data["methods"].tolist()
    rows = []
    for uid, name, truth in masks({x[0] for x in tags}):
        k = indices.get((uid, name))
        if k is None:
            continue
        values = measure(truth, pred[k])
        by_image[uid].append(values)
        by_term[name].append(values)
        rows.append([uid, name, values.tolist()])
    means = np.array([np.mean(s, axis=0) for s in by_image.values()])
    diff = interval(means[:, [-1]] - means)
    report = {
        "columns": ["iou", "precision", "recall", "center"],
        "methods": methods,
        "proposed": len(tags),
        "images": len(by_image),
        "pairs": len(rows),
        "words": len(by_term),
        "all": dict(zip(methods, interval(means), strict=True)),
        "delta": dict(zip(methods, diff, strict=True)),
        "coverage": Counter(w for _, w in tags),
        "by_word": {
            k: {"n": len(v), "means": np.mean(v, axis=0).tolist()}
            for k, v in sorted(by_term.items())
        },
    }
    (out / "localization.json").write_text(json.dumps(report, indent=1) + "\n")
    (out / "matches.json").write_text(json.dumps(rows, separators=(",", ":")) + "\n")
    print(len(rows), len(by_image), len(by_term))
    for k in methods:
        print(
            k,
            np.array(report["all"][k])[:, 0].round(4),
            np.array(report["delta"][k][0]).round(4),
        )


if __name__ == "__main__":
    main()
