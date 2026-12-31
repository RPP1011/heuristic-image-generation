"""Diagnostic only. Encode from all six training-style depth maps of a new subject."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

from .bench import shape
from .fetch import ROOT
from .observe import K, fields
from .program import WEIGHTS, Linear, Vocabulary, pack, points, unpack
from .render import view


def project(model, field):
    if isinstance(model, Linear):
        q = (model.basis @ (field - model.mean) - model.low) / model.step
        return np.rint(q).clip(0, K - 1).astype(int)
    return np.argmin(
        np.sum((model.bank - field[model.cells][:, None]) ** 2, axis=2), axis=1
    )


def analyze(ticket):
    case, ref, info = ticket
    targets = [view(ref, j)[1] for j in range(3)]
    out = {}
    for name, (q, field, error_old, error_new) in info.items():
        xyz, _ = points(field)
        ious = []
        for j, fg in enumerate(targets):
            mask = view(xyz, j)[1]
            ious.append((fg & mask).sum() / max(1, (fg | mask).sum()))
        out[name] = {
            "code": q,
            "distance": shape(ref, xyz)["distance"],
            "iou": float(np.mean(ious)),
            "two_view_sse": error_old,
            "depth_sse": error_new,
            "two_view_iou": case["scores"][name]["iou"],
        }
    return {"id": case["id"], "results": out}


def encode(case, ref, models):
    f = fields(ref)
    proposal = {}
    for name, model in models.items():
        q = project(model, f)
        z = model.decode(q)
        prev = model.decode(unpack(bytes.fromhex(case["trace"][name]["hex"])))
        proposal[name] = (
            pack(q).hex(),
            z,
            float(((prev - f) ** 2).sum()),
            float(((z - f) ** 2).sum()),
        )
    return case, ref, proposal


if __name__ == "__main__":
    cases = json.loads(Path("run/assembly_test.json").read_text())["cases"]
    with np.load(WEIGHTS) as w:
        models = {name: Vocabulary(w, name) for name in ["grid", "learned"]}
        models["linear"] = Linear(w)
    with h5py.File(ROOT / "test0.h5") as f:
        jobs = [encode(r, f["data"][r["id"]], models) for r in cases]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(analyze, jobs))
    stats = {}
    for name in models:
        scores = [r["results"][name] for r in rows]
        stats[name] = {
            key: float(np.mean([r[key] for r in scores]))
            for key in scores[0]
            if key != "code"
        }
    print(stats)
    Path("run/assembly_capacity.json").write_text(
        json.dumps({"summary": stats, "rows": rows}, allow_nan=False, indent=1) + "\n"
    )
