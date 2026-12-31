"""Reacquire five independently encoded groups across disjoint range observations."""

import json
from pathlib import Path

import numpy as np

from .local import FILE, Local
from .local_study import compare, subjects
from .part_transfer import consistency, transfer
from .part_words import pack
from .register import align
from .rotate_data import shell, split
from .rotor import angle, pack_rotation, unpack_rotation

REPORT = Path("run/assembly_part_repeat.json")


def compare_shells(model, left, observed, probes):
    code, _ = model.encode(observed)
    right = model.decode(code)
    out = {}
    for method, mapping in [
        ("order", {"match": list(range(5))}),
        ("centers", transfer(*left, *right, simple=True)),
        ("shape", transfer(*left, *right)),
    ]:
        out[method] = {**mapping, **consistency(*left, *right, mapping, probes)}
    return {"hex": pack(code).hex(), "scores": out}


def test_case(model, i, xyz):
    t = split(i, xyz)
    remaining = np.setdiff1d(np.arange(len(xyz)), np.r_[t.source_ids, t.reference_ids])
    ref = xyz[t.reference_ids]
    q, _ = model.encode(t.a)
    left = model.decode(q)
    pose, trace = align(t.a, t.b)
    raw = pack_rotation(pose["refine"])
    estimate = unpack_rotation(raw)
    # Re-rasterize in the estimated object frame before independent decomposition.
    target = shell(t.b @ estimate.T)
    return {
        "id": i,
        "source": pack(q).hex(),
        "pose": raw.hex(),
        "degrees": angle(t.rotation, estimate),
        "gap": trace["relative_gap"],
        "upright": compare_shells(model, left, shell(xyz[remaining]), ref),
        "rotated": compare_shells(model, left, target, ref),
        "supplied": compare_shells(model, left, shell(t.b @ t.rotation.T), ref),
    }


def main():
    with np.load(FILE) as w:
        model = Local(w)
    rows = []
    for i, p in subjects():
        rows.append(test_case(model, i, p))
        if len(rows) % 32 == 0:
            print(len(rows), flush=True)
    results = {
        mode: compare(
            {
                key: [r[mode]["scores"][key]["mean"] for r in rows]
                for key in ("order", "centers", "shape")
            },
            "shape",
        )
        for mode in ("upright", "rotated", "supplied")
    }
    results["penalty"] = compare(
        {
            m: [r[m]["scores"]["shape"]["mean"] for r in rows]
            for m in ("upright", "rotated", "supplied")
        },
        "upright",
    )
    REPORT.write_text(
        json.dumps({"summary": results, "cases": rows}, indent=1, allow_nan=False)
        + "\n"
    )
    print(results)


if __name__ == "__main__":
    main()
