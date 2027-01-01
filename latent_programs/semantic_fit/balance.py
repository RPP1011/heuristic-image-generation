"""Post-audit diagnosis on the auxiliary label set. Keep the structural model fixed."""

import json

import numpy as np

from .recognize import classify, describe, fit, frame, splits
from .sources import CACHE, ROSTER, RUN, load_skill


def balanced(x, y, names, base_size):
    return fit(x, y, names, base_size, weighted=True)


def experiment():
    names = sorted(ROSTER)
    entries = [
        (uid, n, j % 4)
        for n, row in splits()["labels"].items()
        for j, uid in enumerate(row)
    ]
    entries.extend((uid, n, -1) for n, row in ROSTER.items() for uid in row)
    s = load_skill()
    x = []
    for uid, n, j in entries:
        ref, b = frame(uid) if j >= 0 else s.reference(CACHE / f"{uid}.jpg")
        v, k = describe(ref, b)
        x.append(v)
    x = np.stack(x)
    y = np.array([names.index(n) for uid, n, j in entries])
    folds = np.array([j for uid, n, j in entries])
    rows = []
    for f in range(4):
        train = folds != f
        ix = np.where(~train)[0]
        data = [{"uid": entries[i][0], "truth": entries[i][1], "fold": f} for i in ix]
        for tag, method in (("equal_photo", fit), ("equal_class", balanced)):
            w = method(x[train], y[train], names, k)
            scores = classify(w, x[ix])
            for r, q in zip(data, scores, strict=True):
                r[tag] = names[q.argmax()]
        rows.extend(data)
    summary = {}
    for tag in ("equal_photo", "equal_class"):
        counts = {
            n: [
                sum(r[tag] == r["truth"] == n for r in rows),
                sum(r["truth"] == n for r in rows),
            ]
            for n in names
        }
        summary[tag] = {
            "class_counts": counts,
            "total_correct": sum(a for a, b in counts.values()),
            "n": len(rows),
            "macro_accuracy": float(np.mean([a / b for a, b in counts.values()])),
        }
    print(summary)
    (RUN / "v2/balance.json").write_text(
        json.dumps({"summary": summary, "cases": rows}, indent=2) + "\n"
    )


if __name__ == "__main__":
    experiment()
