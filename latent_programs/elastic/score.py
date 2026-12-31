"""Score exact distributions against the previous, fixed evaluation units only."""

import json
from zipfile import ZipFile

import cv2
import numpy as np
import orjson

from discovery.hidden import interval
from knowledge.fetch import ROOT as ARCHIVES
from knowledge.fetch import digest
from profiles.data import ROOT as UNITS
from profiles.lvis import DIGEST
from profiles.score import polygon

from .data import ROOT
from .predict import METHODS


def distance(x, y):
    square = np.sum(x * x, axis=1)[:, None] + np.sum(y * y, axis=1) - 2 * (x @ y.T)
    return np.sqrt(np.maximum(square, 0) / x.shape[1])


def score(x, p, y):
    half = p @ distance(x, x) @ p / 2
    center = p @ x
    outputs = []
    for start in range(0, len(y), 512):
        batch = y[start : start + 512].reshape(-1, len(center)).astype(float) / 16
        outputs.append(
            np.column_stack(
                [distance(batch, x) @ p - half, np.square(batch - center).mean(1)]
            )
        )
    return np.concatenate(outputs)


def summarize(words, keys, values):
    result = {}
    for label, names in [
        ("all", words),
        ("original", words[:64]),
        ("lessons", words[64:]),
    ]:
        terms = {}
        for w in names:
            mask = keys[:, 2] == w
            if not mask.any():
                continue
            ids, indices = np.unique(keys[mask, 0], return_inverse=True)
            x = values[mask]
            counts = np.bincount(indices)
            weights = 1 / (len(ids) * counts[indices])
            terms[w] = {
                "images": len(ids),
                "objects": len(x),
                "scores": np.einsum("i,i...->...", weights, x).tolist(),
            }
        d = {"terms": terms, "missing": sorted(set(names) - terms.keys())}
        if terms:
            a = np.stack([r["scores"] for r in terms.values()])
            deltas = interval(a[:, :-1] - a[:, [-1]])
            d.update(
                scores=interval(a),
                reduction=deltas,
                pass_energy=all(row[0][1] > 0 for row in deltas),
            )
        result[label] = d
    return result


def units(dataset):
    if dataset == "coco":
        key, path, name, sha = (
            "outcomes",
            ARCHIVES / "annotations.zip",
            "annotations/instances_train2017.json",
            "113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268",
        )
    else:
        key, path, name, sha = (
            "lvis",
            ARCHIVES / "lvis_v1_val.json.zip",
            "lvis_v1_val.json",
            DIGEST,
        )
    with np.load(UNITS / (key + ".npz")) as f:
        keys = f["keys"]
    assert digest(path) == sha
    lookup = {int(r[1]): i for i, r in enumerate(keys)}
    assert len(lookup) == len(keys)
    targets = [None] * len(keys)
    with ZipFile(path) as f:
        data = orjson.loads(f.read(name))
    for a in data["annotations"]:
        i = lookup.get(a["id"])
        if i is None:
            continue
        assert targets[i] is None
        targets[i] = (16 * polygon(a["segmentation"])).astype("uint8")
    assert all(t is not None for t in targets)
    return keys, np.stack(targets)


def run(dataset):
    cv2.setNumThreads(1)
    with np.load(ROOT / "predictions.npz") as f:
        assert f["methods"].tolist() == METHODS
        names, poses, x = f["words"], f["pose"], f["masks"]
    words = list(dict.fromkeys(names.tolist()))
    keys, targets = units(dataset)
    print(dataset, len(keys), flush=True)
    values = np.full((len(keys), len(METHODS), 2), np.nan)
    for w in words:
        hits = keys[:, 2] == w
        if not hits.any():
            continue
        poses_of_word = names == w
        p = np.tile(0.81 ** poses[poses_of_word], 2)
        p /= p.sum()
        y = targets[hits]
        for j in range(len(METHODS)):
            a = x[poses_of_word, j]
            samples = (
                np.concatenate([a, a[:, :, ::-1]]).reshape(len(p), -1).astype(float)
                / 16
            )
            values[hits, j] = score(samples, p, y)
    assert np.isfinite(values).all()
    result = summarize(words, keys, values)
    result.update(
        methods=METHODS,
        columns=["energy", "brier"],
        objects=len(keys),
        images=len(set(keys[:, 0])),
    )
    (ROOT / (dataset + ".json")).write_text(json.dumps(result, indent=1) + "\n")
    np.savez_compressed(ROOT / (dataset + ".npz"), keys=keys, values=values)
    for label in ("all", "original", "lessons"):
        d = result[label]
        if d["terms"]:
            print(
                label,
                len(d["terms"]),
                np.round(np.array(d["reduction"])[:, 0], 6),
                flush=True,
            )


if __name__ == "__main__":
    for dataset in ["coco", "lvis"]:
        run(dataset)
