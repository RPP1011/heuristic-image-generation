"""Follow-up control on the same predictions, with no learned distance weights."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import trimesh

from .bench import shape
from .distance_eval import REPORT, candidate, draw, image_stats, reference
from .fetch import ROOT
from .local import FILE, Local
from .local_study import compare
from .range_study import halves, rendered
from .range_words import unpack

DEST = Path("run/assembly_repair_control.json")


def measure(row):
    i = row["id"]
    b = halves(i)[1]
    with h5py.File(ROOT / "test0.h5") as f:
        ref = f["data"][i][b]
        ids = f["seg"][i][b]
    with np.load(FILE) as w:
        model = Local(w)
    _, dx, truth, shifted = reference(ref, ids)
    records, _ = unpack(bytes.fromhex(row["program"]))
    assert dx * 32 == row["shift_steps"]
    failure = None
    try:
        fused, parts, trace = candidate(model, None, records, "density_repair")
    except ValueError as e:
        failure = str(e)
        fused, parts, trace = candidate(model, None, records, "half")
    xyz, _ = trimesh.sample.sample_surface(fused, 2048, seed=3923 + i)
    original = rendered(ref, truth)[0]
    observed = rendered(xyz, np.zeros(len(xyz), bool))[0]
    target, orange = rendered(shifted, truth)
    _, fg, chosen = draw(parts, row["command"], dx)
    groups = trimesh.graph.connected_component_labels(
        fused.edges, node_count=len(fused.vertices)
    )
    areas = np.bincount(groups[fused.faces[:, 0]], weights=fused.area_faces)
    scores = {
        **shape(ref, xyz),
        **image_stats(observed, original, target, orange, fg, chosen),
        "single": int(len(areas) == 1),
        "bodies": len(areas),
        "loose": float(1 - areas.max() / areas.sum()),
    }
    if trace.get("added") == 0:
        for k, v in scores.items():
            np.testing.assert_allclose(v, row["scores"]["half"][k])
    return {"id": i, "scores": scores, "update": trace, "failure": failure}


def main():
    cases = json.loads(REPORT.read_text())["cases"]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(measure, cases))
    stats = {}
    for k in (
        "single",
        "bodies",
        "loose",
        "f1",
        "distance",
        "projection",
        "shift",
        "paint",
    ):
        values = {m: [r["scores"][m][k] for r in cases] for m in ("repair", "half")}
        values["density_repair"] = [r["scores"][k] for r in rows]
        stats[k] = compare(values, "density_repair")
        print(k, {m: round(v["mean"], 5) for m, v in stats[k].items()})
    DEST.write_text(
        json.dumps({"summary": stats, "cases": rows}, indent=1, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
