"""Only join keypoints and unmasked source pixels after sealing the fields."""

import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from constellations.evaluate_fill import annotations
from constellations.fill import photos
from constellations.score import result
from discovery.hidden import interval
from transport.score import errors

from .data import ROOT
from .predict import METHODS, PREVIOUS, SCALE, clip_tasks

YX = np.indices((128, 128))[::-1].transpose(1, 2, 0).astype("f")


def write(name, value):
    (ROOT / (name + ".json")).write_text(json.dumps(value, indent=1) + "\n")


def sample(photo, delta):
    positions = YX + cv2.resize(delta, (128, 128), interpolation=cv2.INTER_LINEAR)
    pred = cv2.remap(
        photo, positions, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    outside = ((positions < 0) | (positions > 127)).any(2)
    return pred, outside


def appearance(src, dst, fields, k):
    start = 32 * k

    def signal(image):
        cut = image[start : start + 32].astype(float)
        y = cv2.cvtColor(cut.astype("f"), cv2.COLOR_RGB2GRAY).astype(float)
        return cut[1:-1], np.stack(np.gradient(y))[:, 1:-1].ravel()

    x, u = signal(src)
    rows = []
    for d in fields:
        image, outside = sample(dst, d)
        y, v = signal(image)
        rows.append(
            [
                abs(x - y).mean(),
                float((u @ v) / max(1e-12, np.linalg.norm(u) * np.linalg.norm(v))),
                outside[start + 1 : start + 31].mean(),
            ]
        )
    return rows


def pair(job):
    cv2.setNumThreads(1)
    i, (a, b), d = job
    return appearance(photos()[a], photos()[b], d, i % 4)


def rgb(units, values, methods=METHODS):
    groups = defaultdict(list)
    for key, item in zip(units, values, strict=True):
        groups[key].append(item)
    means = {k: np.mean(v, 0).tolist() for k, v in sorted(groups.items())}
    x = np.array(list(means.values()))
    delta = interval(x[:, [-1]] - x[:, :-1])
    return {
        "units": len(x),
        "trials": len(values),
        "fields": ["mae", "gradient_cosine", "outside"],
        "methods": methods,
        "groups": means,
        "means": interval(x),
        "delta": delta,
        "pass": all(d[0][2] < 0 and d[1][1] > 0 for d in delta),
    }


def report(names, counts, distance, hidden, methods=METHODS):
    index = np.repeat(np.arange(len(counts)), counts)
    out = {}
    for k, take in [
        ("hidden", hidden),
        ("visible", ~hidden),
        ("all", np.ones_like(hidden)),
    ]:
        n = np.bincount(index[take], minlength=len(counts))
        used = n > 0
        doc = result(names[used], n[used], distance[:, take], methods=methods)
        for label in ["transfer", "geometry", "orientation"]:
            del doc[label]
        doc["empty_pairs"] = int((~used).sum())
        doc["missing_categories"] = sorted(
            {v.split(":")[-1] for v in names} - doc["categories"].keys()
        )
        out[k] = doc
    out["recovery"] = all(d[1][1] > 0 for d in out["hidden"]["paired_delta"][:-1])
    out["retention"] = out["visible"]["paired_delta"][3][1][1] > -0.005
    return out


def fields():
    with np.load(ROOT / "spair.npz") as f, np.load(PREVIOUS / "filled.npz") as g:
        assert (
            f["scale"] == g["scale"] == SCALE
            and list(g["methods"]) + list(f["methods"]) == METHODS
        )
        np.testing.assert_array_equal(f["mirror"], g["flipped"])
        return np.concatenate([g["delta"], f["delta"]], axis=1).astype("f") / SCALE


def run():
    cv2.setNumThreads(1)
    with np.load(ROOT / "clips.npz") as f:
        jobs = f["jobs"].tolist()
        assert jobs == [list(map(str, j)) for j in clip_tasks()]
        assert f["methods"].tolist() == METHODS
        data = f["delta"].astype("f") / f["scale"].item()
    rows = [
        appearance(np.load(a), np.load(b), d, int(i))
        for (_, i, a, b), d in zip(jobs, data, strict=True)
    ]
    units = [r[0] for r in jobs]
    np.savez_compressed(ROOT / "clip-rgb.npz", units=units, values=rows)
    clip = rgb(units, rows)
    write("clip-rgb", clip)
    print("ovis", np.round(np.array(clip["means"])[:, :, 0], 4), flush=True)
    flow = fields()
    names = []
    distances = []
    hidden = []
    for i, ((name, r), d) in enumerate(zip(annotations(), flow, strict=True)):
        names.append(name)
        distances.append(errors(r, d))
        y = (np.array(r["src_kps"])[:, 1] + 0.5) / r["src_imsize"][1]
        hidden.append(np.floor(y * 4) == i % 4)
    records = {
        "names": np.array(names),
        "counts": np.array(list(map(len, hidden))),
        "hidden": np.concatenate(hidden),
        "distance": np.concatenate(distances, axis=1),
    }
    with np.load(PREVIOUS / "fill-distances.npz") as f:
        for k, v in records.items():
            np.testing.assert_array_equal(v[:7] if k == "distance" else v, f[k])
    np.savez_compressed(ROOT / "landmarks.npz", **records)
    score = report(**records)
    write("landmarks", score)
    for k in ("hidden", "visible"):
        print(k, np.round(np.array(score[k]["mean"])[:, 1, 0], 5), flush=True)
    pairs = json.loads((PREVIOUS / "held.json").read_bytes())["pairs"]
    with ProcessPoolExecutor(2) as pool:
        rows = list(
            pool.map(
                pair,
                [(i, p, d) for i, (p, d) in enumerate(zip(pairs, flow, strict=True))],
                chunksize=12,
            )
        )
    units = [n.split(":")[-1] for n in names]
    np.savez_compressed(ROOT / "spair-rgb.npz", units=units, values=rows)
    d = rgb(units, rows)
    write("spair-rgb", d)
    print("spair", np.round(np.array(d["means"])[:, :, 0], 4), flush=True)


if __name__ == "__main__":
    run()
