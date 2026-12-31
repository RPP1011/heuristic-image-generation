"""Compare decoded colors with all contributors. Reuse registration across materials."""

import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from contours.audit import check
from contours.episodes import episodes
from discovery.hidden import interval
from discovery.review import tasks
from recurrence.fit import view

from . import aligned, generate
from .register import registration


def both(item):
    phase, data = item
    # Cache is scoped to one word. The same pictures can depict multiple words.
    cache = {}
    observations = {}

    def replay(group):
        key = tuple((v.uid, mirror) for v, mirror in group)
        if key not in cache:
            cache[key] = registration(group)
        return cache[key]

    def observe(record):
        if record[0] not in observations:
            observations[record[0]] = view(record)
        return observations[record[0]]

    return [
        check(data, phase, m.ROOT, m.vocabulary, m.plan, observe, replay)
        for m in [aligned, generate]
    ]


def main():
    members = defaultdict(list)
    for key, (_, terms, seed) in tasks().items():
        for i, w in enumerate(terms[::2]):
            members[w].append((key, i, terms, seed))
    rows = [{}, {}]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for phase, name in [("fit", "base"), ("lessons", "lessons")]:
            jobs = [
                (name, (w, records, members[w]))
                for w, records in sorted(episodes(phase).items())
            ]
            for pair in pool.map(both, jobs):
                for r, x in zip(rows, pair, strict=True):
                    r.update(x)
            print(phase, len(rows[0]), flush=True)
    for data, m in zip(rows, [aligned, generate], strict=True):
        assert len(data) == 720
        grouped = defaultdict(list)
        for row in data.values():
            grouped[row["word"]].append(np.min(row["mae"], axis=1))
        out = {
            "columns": ["canonical", "registered"],
            "closest_mean_by_word": interval(
                np.stack([np.mean(v, 0) for v in grouped.values()])
            ),
            "minimum": np.min([r["mae"] for r in data.values()], axis=(0, 2)).tolist(),
            "subjects": data,
        }
        print(m.ROOT, out["closest_mean_by_word"], out["minimum"])
        (m.ROOT / "resemblance.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
