"""Compare all 720 rendered subjects per fit with their three contributing views."""

import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from contours.audit import check
from discovery.hidden import interval
from discovery.review import tasks
from recurrence.fit import view

from . import fixed, generate


def run(model, *, observer=view):
    root = model.ROOT
    members = defaultdict(list)
    for key, (kind, terms, seed) in tasks().items():
        for i, word in enumerate(terms[::2]):
            members[word].append((key, i, terms, seed))
    rows = {}
    for name in ["base", "lessons"]:
        sources = json.loads((root / (name + "-sources.json")).read_bytes())
        data = {
            w: [
                (uid, (w, 0.0))
                for uid in sorted({u for p in poses for u in p["sources"]})
            ]
            for w, poses in sources.items()
        }
        items = [(w, records, members[w]) for w, records in sorted(data.items())]
        with ProcessPoolExecutor(max_workers=2) as pool:
            for part in pool.map(
                partial(
                    check,
                    phase=name,
                    root=root,
                    lexicon=model.vocabulary,
                    planner=model.plan,
                    observe=observer,
                ),
                items,
            ):
                rows.update(part)
        print(name, len(rows), flush=True)
    assert len(rows) == 720
    groups = defaultdict(list)
    for row in rows.values():
        groups[row["word"]].append(np.min(row["mae"], axis=1))
    errors = np.array([np.mean(v, axis=0) for v in groups.values()])
    report = {
        "columns": ["canonical", "registered"],
        "closest_mean_by_word": interval(errors),
        "minimum": np.min([x["mae"] for x in rows.values()], axis=(0, 2)).tolist(),
        "subjects": rows,
    }
    (root / "resemblance.json").write_text(json.dumps(report, indent=1) + "\n")
    print(report["closest_mean_by_word"], report["minimum"])


if __name__ == "__main__":
    for model in [fixed, generate]:
        run(model)
