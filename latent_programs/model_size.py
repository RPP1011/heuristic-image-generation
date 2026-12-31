"""Inventory of required learned and example-based model assets, without judges."""

import hashlib
import json
from pathlib import Path

import numpy as np

BASE = ("run/book.npy", "run/region_atlas.json", "cache/regions/bank.npz")
POSE = ("run/action_rules.json", "run/action_context.json", "cache/actions/actors.npz")
EXPANSION = ("run/lvis_atlas.json", "cache/regions/lvis.npz")


def inspect_file(name):
    p = Path(name)
    info = {
        "file_bytes": p.stat().st_size,
        "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
    }
    if p.suffix == ".npz":
        with np.load(p, allow_pickle=False) as archive:
            arrays = list(archive.values())
            grids = [v for v in arrays if v.ndim == 3]
            assert all(v.shape[-1] == 5 and v.dtype == np.uint8 for v in grids)
            info.update(
                array_bytes=sum(v.nbytes for v in arrays),
                regions=len(grids),
                cells=sum(v.size // 5 for v in grids),
            )
    elif p.suffix == ".npy":
        array = np.load(p, allow_pickle=False)
        info.update(
            array_bytes=array.nbytes,
            shape=list(array.shape),
            dtype=str(array.dtype),
            values=array.size,
        )
    return info


def inventory():
    files = {p: inspect_file(p) for p in BASE + POSE + EXPANSION}
    totals = {}
    for name, paths in [
        ("RegionModel and PhotoEditor", BASE),
        ("RigModel", BASE + POSE),
        ("Expanded", BASE + EXPANSION),
    ]:
        totals[name] = {
            "files": paths,
            **{
                k: sum(files[p].get(k, 0) for p in paths)
                for k in ("file_bytes", "array_bytes", "regions", "cells")
            },
        }
    return {"files": files, "totals": totals}


if __name__ == "__main__":
    report = inventory()
    Path("run/model_size.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["totals"], indent=2))
