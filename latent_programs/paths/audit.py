"""Use the actual bounded registration when comparing each new subject to its inputs."""

import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from consensus.fusion import registered as original
from contours.audit import check
from discovery.hidden import interval
from discovery.review import tasks
from recurrence.fit import view

from .align import registered
from .studio import MODELS


def run(model):
    root = model.ROOT
    members = defaultdict(list)
    for key, (_, terms, seed) in tasks().items():
        for i, word in enumerate(terms[::2]):
            members[word].append((key, i, terms, seed))
    rows = {}
    for name in ["base", "lessons"]:
        sources = json.loads((root / (name + "-sources.json")).read_bytes())
        items = [
            (
                w,
                [
                    (k, (w, 0.0))
                    for k in sorted({k for p in poses for k in p["sources"]})
                ],
                members[w],
            )
            for w, poses in sources.items()
        ]
        with ProcessPoolExecutor(max_workers=2) as pool:
            for part in pool.map(
                partial(
                    check,
                    phase=name,
                    root=root,
                    lexicon=model.vocabulary,
                    planner=model.plan,
                    observe=view,
                    registration=registered if model is MODELS[2] else original,
                ),
                items,
            ):
                rows.update(part)
        print(root, name, len(rows), flush=True)
    assert len(rows) == 720
    groups = defaultdict(list)
    for row in rows.values():
        groups[row["word"]].append(np.min(row["mae"], axis=1))
    result = {
        "columns": ["canonical", "registered"],
        "closest_mean_by_word": interval(
            np.stack([np.mean(v, axis=0) for v in groups.values()])
        ),
        "minimum": np.min([r["mae"] for r in rows.values()], axis=(0, 2)).tolist(),
        "subjects": rows,
    }
    (root / "resemblance.json").write_text(json.dumps(result, indent=1) + "\n")
    print(result["closest_mean_by_word"], result["minimum"], flush=True)


if __name__ == "__main__":
    for model in MODELS[1:]:
        run(model)
