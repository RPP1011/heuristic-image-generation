"""Diagnostic on the frozen exact codes. Compare surfaces at equal sample counts."""

import json
from pathlib import Path

import h5py
import numpy as np
import trimesh

from .bench import shape
from .fetch import ROOT
from .local import FILE, Local
from .mesh import describe, field, fused_skin
from .range_program import decode
from .range_study import REPORT, halves
from .range_words import unpack

DEST = Path("run/assembly_mesh.json")


def evaluate(model, raw, ref, i):
    records, _ = unpack(raw)
    mesh = fused_skin(records, (field(model, r, 4) for r in records), 4)
    xyz, _ = trimesh.sample.sample_surface(mesh, 2048, seed=3923 + i)
    return {
        "id": i,
        "hex": raw.hex(),
        **describe(mesh),
        "mesh": shape(ref, xyz),
        "points": shape(ref, decode(model, raw)[0]),
    }


def main():
    with np.load(FILE) as w:
        model = Local(w)
    cases = json.loads(REPORT.read_text())["cases"]
    rows = []
    with h5py.File(ROOT / "test0.h5") as f:
        for r in cases:
            i = r["id"]
            ref = f["data"][i][halves(i)[1]]
            rows.append(evaluate(model, bytes.fromhex(r["codes"]["exact"]), ref, i))
    summary = {
        "closed": sum(r["closed"] for r in rows),
        "one_body": sum(r["components"] == 1 for r in rows),
        "max_bodies": max(r["components"] for r in rows),
        "mean_faces": float(np.mean([r["faces"] for r in rows])),
    }
    for key in ("mesh", "points"):
        summary[key] = {
            k: float(np.mean([r[key][k] for r in rows])) for k in ("distance", "f1")
        }
    print(summary)
    DEST.write_text(
        json.dumps({"summary": summary, "cases": rows}, indent=1, allow_nan=False)
        + "\n"
    )


if __name__ == "__main__":
    main()
