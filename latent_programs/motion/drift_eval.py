"""Score persistent IDs and rendered tint footprints on separate simulator labels."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from . import crossing, crossing_plane, drift, locked, source
from . import view3d as v
from .crossing_confirm import DEST
from .crossing_eval import CACHE, OUT, digest
from .crossing_program import Program
from .crossing_report import comparison
from .occlusion_movi import FRAMES
from .return_eval import TINT
from .shield_data import DIGESTS

RESULT = OUT.with_name("motion_drift.json")
METHODS = ("group", "color", "motion", "nearest", "fixed")


def build(images, budget):
    cloud, o, r, src = crossing_plane.encode(images, budget)
    code = crossing.pack(crossing.measure(images, src, o, r, cloud))
    return Program(cloud, code, o, r, src)


def labels_at(program, cloud, seg):
    uv, z = crossing.project(cloud, program.o, program.r, program.src[0])
    x, y = np.rint(uv).astype(int).clip(0, 127).T
    return np.where(
        (z > 0) & ((uv >= 0) & (uv < 128)).all(1), seg[y, x].astype(int), -1
    )


def grade(base, edit, ids, initial, final, seg, label):
    delta = np.abs(edit.astype(float) - base).sum(2)
    valid = label > 0 and delta.max() >= 8
    return {
        "source": float(np.mean((initial[ids] == label) & (label > 0))),
        "projected": float(np.mean((final[ids] == label) & (label > 0))),
        "tint": float(delta[seg == label].sum() / delta.sum()) if valid else 0.0,
        "peak": float(delta.max()),
        "id_hash": digest(ids.astype("<i4")),
    }


def run(job):
    cv2.setNumThreads(1)
    rec, images, seg, dynamic = job
    model = build(images[crossing.TIMES], rec["points"])
    views = []
    for view in rec["views"]:
        t = view["time"]
        k = int(np.searchsorted(crossing.TIMES, t) - 1)
        group = drift.discover(model, k)
        picks = group.pop("sets")
        initial = labels_at(model, model.cloud, seg[crossing.TIMES[k]])
        label = int(initial[group["seed"]])
        scores = {}
        for mode, names in (("motion", METHODS[:4]), ("time", ("fixed",))):
            moved, g = crossing.move(
                model.cloud, model.speed, model.src, model.o, model.r, t, mode=mode
            )
            sets = [picks["group" if n == "fixed" else n] for n in names]
            base, edits = locked.draw(
                moved, model.o, model.r, model.src, model.src[k], sets, TINT, gain=g
            )
            metric = v.metrics(images[t], base)
            np.testing.assert_allclose(
                metric["mae"], view["metrics"]["rgb_" + mode]["mae"], atol=1e-6
            )
            final = labels_at(model, moved, seg[t])
            for name, edit, ids in zip(names, edits, sets, strict=True):
                scores[name] = grade(base, edit, ids, initial, final, seg[t], label)
        views.append(
            {
                "time": t,
                "source": int(crossing.TIMES[k]),
                "index": k,
                "label": label,
                "dynamic": bool(label > 0 and dynamic[label]),
                "group": group,
                "scores": scores,
            }
        )
    key = rec["key"]
    np.savez_compressed(CACHE / (key + "_rgb.npz"), cloud=model.cloud, code=model.code)
    case = {
        "key": key,
        "id": rec["id"],
        "hash": digest(model.cloud),
        "motion_hash": digest(model.code),
        "views": views,
    }
    (CACHE / (key + "_rgb.json")).write_text(json.dumps(case, allow_nan=False) + "\n")
    print(key, flush=True)
    return case


def jobs(records, shards):
    for shard in shards:
        if shard == 9:
            expected = (
                OUT.with_name("motion_crossing_shard.sha256").read_text().split()[0]
            )
        else:
            expected = DIGESTS[shard]
        if source.get("test", shard) != expected:
            raise ValueError("wrong video digest")
        for i, scene in enumerate(source.scenes("test", shard)):
            rec = records[f"{shard}_{i:02d}"]
            assert scene["id"] == rec["id"]
            assert [a["time"] for a in rec["views"]] == [FRAMES[j] for j in v.TARGET]
            yield rec, scene["rgb"], scene["seg"], scene["dynamic"]


def summarize(scenes):
    frames = [v for rec in scenes for v in rec["views"]]
    rows = [
        {
            m: {
                field: float(np.mean([f["scores"][m][field] for f in rec["views"]]))
                for field in ("source", "projected", "tint")
            }
            for m in METHODS
        }
        for rec in scenes
    ]
    stats = comparison(rows, [("group", m) for m in METHODS[1:]])
    return {
        "scenes": len(scenes),
        "views": len(frames),
        "moving": sum(a["dynamic"] for a in frames),
        "background": sum(a["label"] <= 0 for a in frames),
        **stats,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("pilot", "confirmation", "report"))
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    cv2.setNumThreads(1)
    if args.stage != "report":
        pilot = args.stage == "pilot"
        cases = json.loads((OUT if pilot else DEST).read_text())["scenes"]
        with ProcessPoolExecutor(3) as pool:
            list(
                pool.map(
                    run,
                    (
                        j
                        for j in jobs(
                            {a["key"]: a for a in cases}, (6, 7) if pilot else (9,)
                        )
                        if not (
                            args.resume
                            and (CACHE / (j[0]["key"] + "_rgb.json")).exists()
                        )
                    ),
                )
            )
    else:
        data = []
        report = {}
        for name, f in (("pilot", OUT), ("confirmation", DEST)):
            group = [
                json.loads((CACHE / (rec["key"] + "_rgb.json")).read_text())
                for rec in json.loads(f.read_text())["scenes"]
            ]
            report[name] = summarize(group)
            data.extend(group)
            print(name, report[name])
        assert len({s["id"] for s in data}) == len(data)
        RESULT.write_text(
            json.dumps({"summary": report, "scenes": data}, allow_nan=False, indent=1)
            + "\n"
        )
