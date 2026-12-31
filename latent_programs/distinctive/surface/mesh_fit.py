"""Project the three registration maps of each regrouped pose onto the editable lattice."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import cv2
import numpy as np

from contours.fit import XY, register
from elastic.fit import constrain
from elastic.mesh import DRAWS, lattice
from elastic.predict import inspect
from recurrence.fit import view

from .data import ROOT


def term(item):
    cv2.setNumThreads(1)
    word, entries = item

    @lru_cache(maxsize=20)
    def get(uid):
        return view((uid, (word, 0.0)))

    fields = []
    checks = []
    for row in entries:
        group = [
            (get(uid), flip)
            for uid, flip in zip(row["sources"], row["mirror"], strict=True)
        ]
        _, maps = register(group, return_maps=True)
        nodes, _ = constrain(maps - XY)
        fields.append(nodes)
        checks.extend(inspect(lattice(nodes, mix)) for mix in DRAWS)
    return word, fields, checks


def run():
    results = {}
    for phase in ["base", "lessons"]:
        meta = json.loads((ROOT / (phase + "-sources.json")).read_bytes())
        names = []
        codes = []
        with ProcessPoolExecutor(max_workers=2) as pool:
            for w, fields, checks in pool.map(term, meta.items()):
                results[w] = checks
                names.extend([w] * len(fields))
                codes.extend(fields)
        with np.load(ROOT / (phase + ".npz")) as f:
            np.testing.assert_array_equal(names, f["words"])
        np.savez_compressed(ROOT / (phase + "-mesh.npz"), words=names, nodes=codes)
    v = np.concatenate(list(results.values()))
    assert len(v) == 2850
    out = {
        "meshes": len(v),
        "cells": len(v) * 48**2,
        "largest_bound": float(v[:, 0].max()),
        "minimum_corner_determinant": float(v[:, 1].min()),
    }
    print(out)
    out.update(columns=["bound", "minimum_corner_determinant"], by_word=results)
    (ROOT / "mesh.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    run()
