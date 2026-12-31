"""Fresh click and rendered intervention evaluation. See REPLICATION.md."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

from .bench import cohort
from .edits import clicks, score
from .fetch import ROOT
from .observe import masks
from .partition import partition
from .program import WEIGHTS, Vocabulary, pack, points
from .render import view

REPORT = Path("run/assembly_replication.json")


def groups(xyz, slots):
    height = np.argsort(xyz[:, 1], kind="stable")
    bands = np.empty(len(xyz), int)
    bands[height] = 3 * np.arange(len(xyz)) // len(xyz)
    return {"cut": partition(xyz), "bands": bands, "tree": slots // 8}


def selections(xyz, labels, snap):
    result = {name: ids == ids[snap] for name, ids in labels.items()}
    distances = np.sum((xyz - xyz[snap]) ** 2, axis=1)
    nearest = np.zeros(len(xyz), bool)
    nearest[np.argsort(distances, kind="stable")[: result["cut"].sum()]] = True
    return {**result, "near": nearest, "whole": np.ones(len(xyz), bool)}


def paint(xyz, selection, j):
    rgb, fg = view(xyz, j, selection)
    return fg & (rgb[:, :, 0] > rgb[:, :, 2])


def predict(model, obs):
    q, trace = model.encode(obs)
    xyz, ids = points(model.decode(q))
    return xyz, groups(xyz, model.groups[ids]), {"hex": pack(q).hex(), **trace}


def measure(job):
    i, ref, xyz, parts, trace = job
    with h5py.File(ROOT / "test0.h5") as f:
        labels = f["seg"][i]
    metrics = {k: score(ref, labels, xyz, g) for k, g in parts.items()}
    query = max(
        clicks(ref, labels, xyz, parts["cut"]),
        key=lambda r: int(np.sum(labels == r["label"])),
    )
    selections3d = selections(xyz, parts, query["snap"])
    target = labels == query["label"]
    visible = {k: [] for k in selections3d}
    for j in range(3):
        truth = paint(ref, target, j)
        for k, pick in selections3d.items():
            edit = paint(xyz, pick, j)
            visible[k].append(
                float((truth & edit).sum() / max(1, (truth | edit).sum()))
            )
    return {
        "id": i,
        "trace": trace,
        "query": query,
        "scores": metrics,
        "pixels": visible,
        "target_fraction": float(target.mean()),
    }


def compare(matrix, index):
    stats = {}
    for name, x in matrix.items():
        gain = np.array(matrix["cut"]) - x
        stats[name] = {
            "mean": float(np.mean(x)),
            "gain": float(gain.mean()),
            "wins": int((gain > 0).sum()),
            "interval": np.quantile(gain[index].mean(1), [0.025, 0.975]).tolist(),
        }
    return stats


def summarize(rows):
    index = np.random.default_rng(112).integers(len(rows), size=(10000, len(rows)))
    selection = {
        k: [r["scores"][k]["group_iou"] for r in rows] for k in ("cut", "tree", "bands")
    }
    selection["near"] = [r["scores"]["cut"]["nearest_iou"] for r in rows]
    pixels = {k: [np.mean(r["pixels"][k]) for r in rows] for k in rows[0]["pixels"]}
    return {"selection": compare(selection, index), "pixels": compare(pixels, index)}


def main():
    with np.load(WEIGHTS) as w:
        model = Vocabulary(w, "learned")
    cases = cohort("test", 384)[256:]
    seen = set(
        json.loads(Path("run/assembly_contact_scores.json").read_text())["test_ids"]
    )
    seen.update(
        r["id"] for r in json.loads(Path("run/assembly_test.json").read_text())["cases"]
    )
    assert len(cases) == 128 and not seen.intersection(i for i, _ in cases)
    jobs = [(i, ref, *predict(model, masks(ref))) for i, ref in cases]
    rows = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for row in pool.map(measure, jobs):
            rows.append(row)
            if len(rows) % 16 == 0:
                print(len(rows), flush=True)
    summary = summarize(rows)
    print(json.dumps(summary, indent=1))
    REPORT.write_text(
        json.dumps({"summary": summary, "cases": rows}, indent=1, allow_nan=False)
        + "\n"
    )


if __name__ == "__main__":
    main()
