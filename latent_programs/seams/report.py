"""Compare geometry and full images without ranking any output."""

import argparse
import json
from collections import defaultdict

import cv2
import numpy as np

from affinity import generate as motion
from contours.generate import draw
from contours.report import silhouettes
from discovery.hidden import interval
from discovery.review import tasks
from gestures.fixed_report import shape
from quality.report import LABELS, collect, galleries

from . import aligned, direct, generate


def changes(old, new):
    stats = {}
    groups = defaultdict(list)
    for key, (_, words, seed) in tasks().items():
        for j, w in enumerate(words[::2]):
            i, _ = draw(w, seed, words[: 2 * j : 2].count(w), old.vocabulary()[w])
            a, b = [shape(module.ROOT, w, i) for module in (old, new)]
            d = float(1 - (a & b).sum() / (a | b).sum())
            groups[w].append(d)
            stats[f"{key}/{j}"] = [w, i, d]
    return {
        "mean": interval(np.array([np.mean(v) for v in groups.values()])),
        "records": stats,
    }


def disagreement():
    units = []
    moves = []
    skipped = 0
    largest = 0
    for phase in ("base", "lessons"):
        for batches in json.loads(
            (aligned.ROOT / (phase + "-sources.json")).read_text()
        ).values():
            valid = []
            distances = []
            for m in batches:
                d = m["correspondence"]
                distances.append(d["magnitude"])
                largest = max(largest, d["maximum"])
                if d["sites"]:
                    valid.append([d["before"], d["after"]])
                else:
                    skipped += 1
            if valid:
                units.append(np.mean(valid, 0))
            moves.append(np.mean(distances))
    x = np.stack(units)
    return {
        "columns": ["luminance", "chroma"],
        "terms": len(units),
        "skipped_modes": skipped,
        "shift": interval(np.array(moves)),
        "max_shift": largest,
        "means": interval(x),
        "delta": interval(x[:, 1] - x[:, 0]),
    }


def report(old, new):
    result = {"fields": LABELS, "groups": collect(new.ROOT, old.ROOT)}
    if new != direct:
        result.update(
            outline=changes(old, new), silhouettes=silhouettes((old.plan, new.plan))
        )
        print(result["outline"]["mean"])
    if new == aligned:
        result["agreement"] = disagreement()
        print(result["agreement"])
    (new.ROOT / "report.json").write_text(json.dumps(result, indent=1) + "\n")
    galleries(new.ROOT, old.ROOT)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--paired", action="store_true")
    if parser.parse_args().paired:
        report(generate, aligned)
        report(aligned, direct)
    else:
        report(motion, generate)
