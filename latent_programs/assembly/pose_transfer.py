"""Reacquire an edited object after rotation and render the stored program."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree

from .capacity import project
from .fetch import ROOT
from .observe import fields
from .partition import partition
from .program import WEIGHTS, Linear, Vocabulary, pack, points
from .register import align
from .render import view
from .rotate_data import trials
from .rotor import angle, pack_rotation, unpack_rotation

REPORT = Path("run/assembly_pose.json")


def encode(model, source):
    q = project(model, fields(source))
    xyz = points(model.decode(q))[0]
    return pack(q).hex(), xyz, partition(xyz)


def boundaries(xyz, g):
    return np.array(
        [(xyz[g == j, 1].max() + xyz[g == j + 1, 1].min()) / 2 for j in (0, 1)]
    )


def quantize(matrix):
    data = pack_rotation(matrix)
    return data.hex(), unpack_rotation(data)


def estimate(a, b, source, linear):
    rotations, track = align(source, b)
    raw, rtrack = align(a, b)
    pca, ptrack = align(linear, b)
    rotations.update(world=np.eye(3), shell=raw["refine"], linear=pca["refine"])
    return {k: quantize(r) for k, r in rotations.items()}, {
        "source": track,
        "shell": rtrack,
        "linear": ptrack,
    }


def transfer(xyz, groups, target, rotations):
    limits = boundaries(xyz, groups)
    local = {k: target @ r.T for k, r in rotations.items() if k != "linear"}
    # Predict groups on the fresh shell without a click, correspondence or label.
    selections = {k: np.searchsorted(limits, v[:, 1]) for k, v in local.items()}
    selections["recut"] = partition(local["refine"])
    selections["nearest"] = groups[cKDTree(xyz).query(local["refine"])[1]]
    return selections


def iou(a, b):
    return float((a & b).sum() / max(1, (a | b).sum()))


def queries(xyz, src_label, eval_label):
    choices = []
    for label, count in zip(*np.unique(eval_label, return_counts=True), strict=True):
        ids = np.flatnonzero(src_label == label)
        if count * 20 < len(eval_label) or not len(ids):
            continue
        region = xyz[ids]
        index = ids[np.linalg.norm(region - region.mean(0), axis=1).argmin()]
        choices.append((int(count), int(label), int(index)))
    return sorted(choices, key=lambda c: -c[0])


def local_scores(p, groups, target, mapped, ref, truth, click, pose):
    snap = int(np.linalg.norm(p - click, axis=1).argmin())
    group = int(groups[snap])
    idx = cKDTree(target).query(ref)[1]
    hits = {k: v == group for k, v in mapped.items()}
    k = int(hits["refine"].sum())
    e = np.linalg.norm(target - p[snap] @ pose, axis=1)
    near = np.zeros(len(target), bool)
    near[np.argsort(e, kind="stable")[:k]] = True
    hits["spatial"] = near
    return {
        "group": group,
        "snap": snap,
        "size": k,
        "scores": {m: iou(mask[idx], truth) for m, mask in hits.items()},
    }


def render_masks(p, g):
    views = [view(p, j, g) for j in range(3)]
    return [(fg, fg & (rgb[:, :, 0] > rgb[:, :, 2])) for rgb, fg in views]


def score(job):
    t, source, linear, split_name = job
    code, xyz, groups = source
    linear_code, basis, basis_groups = linear
    estimates, trace = estimate(t.a, t.b, xyz, basis)
    poses = {k: v[1] for k, v in estimates.items()}
    poses["known"] = t.rotation
    mapped = transfer(xyz, groups, t.b, poses)
    with h5py.File(ROOT / (split_name + "0.h5")) as f:
        p = f["data"][t.row]
        seg = f["seg"][t.row]
    src = p[t.source_ids]
    ref = p[t.reference_ids] @ t.rotation
    labels = seg[t.reference_ids]
    tests = queries(src, seg[t.source_ids], labels)
    clicks = []
    for count, label, index in tests:
        r = local_scores(
            xyz, groups, t.b, mapped, ref, labels == label, src[index], poses["refine"]
        )
        clicks.append({"label": label, "count": count, "source_index": index, **r})
    largest = clicks[0]
    truth = render_masks(ref, labels == largest["label"])
    visual = {}
    for name, R in poses.items():
        if name == "linear":
            cloud = basis
            j = np.linalg.norm(cloud - src[largest["source_index"]], axis=1).argmin()
            group = int(basis_groups[j])
            selection = basis_groups == group
        else:
            cloud = xyz
            group = largest["group"]
            selection = groups == group
        masks = render_masks(cloud @ R, selection)
        visual[name] = {
            "piece": group,
            "angle": angle(R, t.rotation),
            "up": float(np.rad2deg(np.arccos(np.clip(R[1] @ t.rotation[1], -1, 1)))),
            "silhouette": [iou(y[0], x[0]) for y, x in zip(truth, masks, strict=True)],
            "paint": [iou(y[1], x[1]) for y, x in zip(truth, masks, strict=True)],
        }
    return {
        "id": t.row,
        "sizes": [len(t.a), len(t.b)],
        "hex": code,
        "linear_hex": linear_code,
        "pose": {k: v[0] for k, v in estimates.items()},
        "reference_pose": t.rotation.tolist(),
        "cuts": boundaries(xyz, groups).tolist(),
        "clicks": clicks,
        "views": visual,
        "trace": trace,
    }


def stats(matrix, idx):
    table = {}
    for name, v in matrix.items():
        gain = np.array(matrix["refine"]) - v
        table[name] = {
            "mean": float(np.mean(v)),
            "median": float(np.median(v)),
            "gain": float(gain.mean()),
            "interval": np.quantile(gain[idx].mean(1), [0.025, 0.975]).tolist(),
            "wins": int((gain > 0).sum()),
        }
    return table


def summary(rows):
    idx = np.random.default_rng(991).integers(len(rows), size=(10000, len(rows)))
    out = {}
    for metric in ("paint", "silhouette"):
        out[metric] = stats(
            {
                k: [np.mean(r["views"][k][metric]) for r in rows]
                for k in rows[0]["views"]
            },
            idx,
        )
    for metric in ("angle", "up"):
        out[metric] = {}
        for k in rows[0]["views"]:
            deg = np.array([r["views"][k][metric] for r in rows])
            out[metric][k] = {
                "median": float(np.median(deg)),
                "mean": float(np.mean(deg)),
                "within15": int((deg <= 15).sum()),
                "over90": int((deg > 90).sum()),
            }
    out["part"] = stats(
        {
            k: [np.mean([c["scores"][k] for c in r["clicks"]]) for r in rows]
            for k in rows[0]["clicks"][0]["scores"]
        },
        idx,
    )
    return out


def main(confirm):
    cases = trials(confirm)
    with np.load(WEIGHTS) as w:
        model = Vocabulary(w, "learned")
        linear = Linear(w)
    jobs = [
        (t, encode(model, t.a), encode(linear, t.a), "test" if confirm else "val")
        for t in cases
    ]
    rows = []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for row in pool.map(score, jobs):
            rows.append(row)
            if len(rows) % 8 == 0:
                print(len(rows), flush=True)
    results = summary(rows)
    path = REPORT if confirm else ROOT / "pose_val.json"
    path.write_text(
        json.dumps({"summary": results, "cases": rows}, indent=1, allow_nan=False)
        + "\n"
    )
    for k, v in results.items():
        print(k, {name: round(x["mean"], 4) for name, x in v.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--confirm", action="store_true")
    main(p.parse_args().confirm)
