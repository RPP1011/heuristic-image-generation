"""Contrast distinct recordings of the same term with neighboring content words."""

import itertools
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import orjson

from affinity.features import describe
from contours.stage import CACHE as SPEECH
from contours.support import preview
from quality.data import CACHE as PHOTOS
from quality.data import targets
from referents.speech import cues

from .data import CACHE, ROOT
from .evidence import FIRST, METHODS, NAMES, anchors, features, predict


def paired(rows, words, omitted):
    selected = defaultdict(list)
    for row in rows:
        # Remove withheld names from competing token lists, preserving clocks and paths.
        filtered = ([t for t in row[0] if not set(t[0].split()) & omitted], row[1])
        for e, (_, other) in cues([filtered], words):
            selected[e[0]].append((e, other))
    return {k: v for k, v in selected.items() if len(v) > 1}


def clip(item):
    cv2.setNumThreads(1)
    uid, events, train = item
    if train:
        full = cv2.imread(str(PHOTOS / (uid + ".jpg")))[:, :, ::-1].copy()
        rgb = preview(full)
    else:
        rgb = cv2.imread(str(CACHE / (uid + ".png")))[:, :, ::-1].copy()
    field = describe(rgb)
    blocks = []
    for w, group in sorted(events.items()):
        for (e, near), (ref, other) in itertools.permutations(group, 2):
            if not len(other):
                continue
            p = anchors(ref)
            points = np.vstack([p, other[:, :2]])
            if train:
                x = features(field, e, near, points)
                # Pair each target location with each alternative in the held recording.
                d = (x[: len(p), None] - x[None, len(p) :]).reshape(-1, len(NAMES))
                both = np.column_stack((d, np.ones(len(d))))
                blocks.append(both.T @ both / len(d))
            else:
                scores = predict(*features(field, e, near, points, shifted=True))
                delta = scores[:, : len(p), None] - scores[:, None, len(p) :]
                blocks.append(
                    [
                        w,
                        len(p) * len(other),
                        ((np.sign(delta) + 1) / 2).mean((1, 2)).tolist(),
                    ]
                )
    if train:
        return uid, len(blocks), np.mean(blocks, axis=0) if blocks else None
    return uid, len(blocks), blocks


def run(train):
    phase = "fit" if train else "test"
    data = orjson.loads(((SPEECH if train else CACHE) / (phase + ".json")).read_bytes())
    spec = targets()
    words = set(spec["words"])
    omitted = set(spec["lessons"]) if train else set()
    if train:
        assert set(data) == set(spec["train"])
    else:
        words.update(spec["lessons"])
    jobs = [
        (uid, g, train)
        for uid, rows in data.items()
        if len(rows) > 1 and (g := paired(rows, words, omitted))
    ]
    counts = {}
    table = {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for uid, n, out in pool.map(clip, jobs):
            counts[uid] = n
            if n:
                table[uid] = out
    ROOT.mkdir(exist_ok=True)
    print(len(jobs), len(table), sum(counts.values()))
    if train:
        a = np.mean(list(table.values()), 0)
        doc = {
            "columns": NAMES,
            "first": FIRST,
            "mean": a[:-1, -1].round(9).tolist(),
            "second": a[:-1, :-1].round(9).tolist(),
        }
        (ROOT / "training.json").write_text(json.dumps(counts, indent=1) + "\n")
        (ROOT / "moments.json").write_text(
            json.dumps(doc, separators=(",", ":")) + "\n"
        )
    else:
        from discovery.hidden import interval

        x = np.stack([np.mean([row[2] for row in rows], 0) for rows in table.values()])
        delta = interval(x[:, [-1]] - x)
        out = {
            "counts": counts,
            "methods": METHODS,
            "mean": interval(x),
            "difference": delta,
            "passed": all(delta[i][1] > 0 for i in (0, 1)),
            "rows": table,
        }
        (ROOT / "ranking.json").write_text(json.dumps(out, indent=1) + "\n")
        print(out["mean"], delta)


if __name__ == "__main__":
    import sys

    run({"train": True, "test": False}[sys.argv[1]])
