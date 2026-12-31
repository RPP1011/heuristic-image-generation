"""Does better placement improve held-out views and visible local edits?"""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree

from . import edits
from .bench import cohort, shape
from .capacity import project
from .coherence import metrics
from .fetch import ROOT
from .local import FILE, Local
from .local_study import compare
from .observe import fields
from .part_words import pack as pack_coarse
from .partition import partition
from .program import WEIGHTS, Linear, Vocabulary, pack, points
from .range_program import decode, encode
from .render import view
from .rotate_data import shell

REPORT = Path("run/assembly_range.json")


def halves(i):
    return np.split(np.random.default_rng(663 + i).permutation(2048), 2)


def programs(model, controls, i, p):
    first, second = halves(i)
    obs = shell(p[first])
    raw, trace = encode(model, obs)
    xyz, leaves = decode(model, raw)
    coarse, _ = model.encode(obs)
    clouds = {
        "exact": xyz,
        "mean": decode(model, raw, mean=True)[0],
        "coarse": model.decode(coarse)[0],
    }
    codes = {"exact": raw.hex(), "coarse": pack_coarse(coarse).hex()}
    f = fields(obs)
    for name, codec in controls.items():
        q = project(codec, f)
        codes[name] = pack(q).hex()
        clouds[name] = points(codec.decode(q))[0]
    return i, p[second], clouds, leaves, codes, trace


def rendered(xyz, mask):
    images = [view(xyz, j, mask) for j in range(3)]
    masks = np.stack([v[1] for v in images])
    orange = np.stack([v[0][:, :, 0] > v[0][:, :, 2] for v in images])
    return masks, masks & orange


def overlap(a, b):
    return ((a & b).sum((1, 2)) / np.maximum(1, (a | b).sum((1, 2)))).tolist()


def assess(job):
    i, p, clouds, leaves, codes, trace = job
    with h5py.File(ROOT / "test0.h5") as f:
        ids = f["seg"][i][halves(i)[1]]
    label = int(np.bincount(ids).argmax())
    target = ids == label
    ref, ref_paint = rendered(p, target)
    region = p[target]
    anchor = region[np.linalg.norm(region - region.mean(0), axis=1).argmin()]
    scores = {}
    for name, xyz in clouds.items():
        parts = partition(xyz)
        selected = int(parts[cKDTree(xyz).query(anchor)[1]])
        masks, paint = rendered(xyz, parts == selected)
        views = overlap(masks, ref)
        pixels = overlap(paint, ref_paint)
        scores[name] = {
            "views": views,
            "edits": pixels,
            "band": selected,
            "iou": float(np.mean(views)),
            "paint": float(np.mean(pixels)),
            "click": edits.score(p, ids, xyz, parts)["group_iou"],
            **metrics(xyz, masks),
            **shape(p, xyz),
        }
    return {
        "id": i,
        "label": label,
        "codes": codes,
        "trace": trace,
        "scores": scores,
        "leaf": edits.score(p, ids, clouds["exact"], leaves),
    }


def main():
    with np.load(FILE) as w:
        model = Local(w)
    with np.load(WEIGHTS) as w:
        controls = {"region": Vocabulary(w, "learned"), "linear": Linear(w)}
    subjects = cohort("test", 1024)[896:]
    earlier = json.loads(Path("run/assembly_local.json").read_text())["cases"]
    assert len(subjects) == 128 and min(i for i, _ in subjects) > max(
        r["id"] for r in earlier
    )
    jobs = [programs(model, controls, i, p) for i, p in subjects]
    rows = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for row in pool.map(assess, jobs):
            rows.append(row)
            if len(rows) % 16 == 0:
                print(len(rows), flush=True)
    results = {}
    for key in [
        "iou",
        "paint",
        "click",
        "distance",
        "f1",
        "loose2d",
        "loose3d",
        "area",
    ]:
        table = {
            name: [r["scores"][name][key] for r in rows] for name in rows[0]["scores"]
        }
        if key == "click":
            table["leaves"] = [r["leaf"]["group_iou"] for r in rows]
        results[key] = compare(table, "exact")
        print(key, {name: round(s["mean"], 4) for name, s in results[key].items()})
    REPORT.write_text(
        json.dumps({"summary": results, "cases": rows}, indent=1, allow_nan=False)
        + "\n"
    )


if __name__ == "__main__":
    main()
