"""Recreate the small development screen from frozen weights, without test access."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import trimesh

from . import band, mesh
from .bench import cohort, shape
from .distance import Distances, surface
from .level_sets import pieces
from .local import FILE, Local
from .range_program import encode
from .range_study import halves
from .range_words import unpack
from .rotate_data import shell

SUB = 3


def run(case):
    i, p = case
    with np.load(FILE) as w:
        model = Local(w)
    d = Distances()
    a, b = halves(i)
    raw, _ = encode(model, shell(p[a]))
    records, _ = unpack(raw)
    results = {}

    def measure(key, s):
        xyz = trimesh.sample.sample_surface(s, 2048, seed=3923 + i)[0]
        results[key] = {
            **shape(p[b], xyz),
            "bodies": int(s.body_count),
            "single": int(s.body_count == 1),
        }

    for mode in ("constant", "affine", "global"):
        margins = [d.predict(r, SUB, mode=mode)[0] for r in records]
        for offset in (-0.15, 0.0, 0.15):
            grids = [surface(v, offset)[0] for v in margins]
            measure(f"{mode}_{offset}", mesh.fused_skin(records, grids, SUB))
    for mode in ("old", "band", "half", "joined", "repair"):
        grids, _ = pieces(model, d, records, SUB, mode)
        measure(mode, mesh.fused_skin(records, grids, SUB))
    measure("guard", band.fused(model, raw, SUB))
    return results


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(run, cohort("val", 24)))
    stats = {
        k: {name: float(np.mean([r[k][name] for r in rows])) for name in v}
        for k, v in rows[0].items()
    }
    print(stats)
    Path("run/assembly_surface_val.json").write_text(
        json.dumps({"summary": stats, "cases": rows}, indent=1, allow_nan=False) + "\n"
    )
