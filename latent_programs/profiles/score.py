"""Score the committed forecasts. This module alone opens evaluation polygons."""

import json
from collections import defaultdict
from zipfile import ZipFile

import cv2
import numpy as np
import orjson

from discovery.hidden import interval
from knowledge.fetch import ROOT as ARCHIVES
from knowledge.fetch import digest

from .data import ROOT
from .model import MARGIN, N
from .predict import METHODS

COLUMNS = ["brier", "soft_iou", "iou"]


def polygon(segments):
    parts = [np.asarray(p, dtype=float).reshape(-1, 2) for p in segments if len(p) >= 6]
    if not parts:
        return None
    points = np.concatenate(parts)
    lo, hi = points.min(0), points.max(0)
    if not np.isfinite(points).all() or np.any(hi <= lo):
        return None
    q = 4 * N
    image = np.zeros((q, q), "uint8")
    scale = q / (MARGIN * max(hi - lo))
    for part in parts:
        xy = (part - (hi + lo) / 2) * scale + (q - 1) / 2
        cv2.fillPoly(image, [np.rint(xy * 16).astype("int32")], 1, shift=4)
    if not image.any():
        return None
    return image.reshape(N, 4, N, 4).mean((1, 3))


def measure(v, target):
    mse = np.mean((v - target) ** 2, axis=(1, 2))
    overlap = (v * target).sum((1, 2))
    soft = overlap / (v.sum((1, 2)) + target.sum() - overlap)
    hits = v >= 0.5
    binary = target >= 0.5
    union = (hits | binary).sum((1, 2))
    iou = (hits & binary).sum((1, 2)) / np.maximum(1, union)
    return np.column_stack([mse, soft, iou])


def summarize(rows, words):
    byword = defaultdict(lambda: defaultdict(list))
    for uid, ann, word, values in rows:
        byword[word][uid].append(values)
    summaries = {}
    for group, subset in [
        ("all", words),
        ("original", words[:64]),
        ("lessons", words[64:]),
    ]:
        terms = {}
        for w in subset:
            if w in byword:
                d = byword[w]
                m = np.mean([np.mean(v, axis=0) for v in d.values()], axis=0)
                terms[w] = {
                    "photos": len(d),
                    "instances": sum(map(len, d.values())),
                    "mean": m.tolist(),
                }
        if not terms:
            summaries[group] = {"missing": list(subset), "terms": {}}
            continue
        x = np.array([s["mean"] for s in terms.values()])
        delta = interval((x[:, [-1]] - x) * [-1, 1, 1])
        geometry = interval((x[:, 4] - x[:, 3]) * [-1, 1, 1])
        summaries[group] = {
            "missing": sorted(set(subset) - terms.keys()),
            "instances": sum(m["instances"] for m in terms.values()),
            "mean": interval(x),
            "reduction_vs": delta,
            "decoded_over_previous": geometry,
            "evidence": all(delta[i][0][1] > 0 for i in [0, 1]),
            "forecast_gain": all(delta[i][0][1] > 0 for i in [2, 3]),
            "decoded_gain": geometry[0][1] > 0,
            "terms": terms,
        }
    return summaries


def run():
    cv2.setNumThreads(1)
    with np.load(ROOT / "predictions.npz") as f:
        words = f["words"].tolist()
        assert f["methods"].tolist() == METHODS
        maps = dict(zip(words, f["forecasts"].astype(float) / 65535, strict=True))
    ids = set(map(int, json.loads((ROOT / "split.json").read_bytes())["test_ids"]))
    archive = ARCHIVES / "annotations.zip"
    assert (
        digest(archive)
        == "113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268"
    )
    with ZipFile(archive) as arc:
        data = orjson.loads(arc.read("annotations/instances_train2017.json"))
    assert ids <= {r["id"] for r in data["images"]}
    names = {r["id"]: r["name"] for r in data["categories"]}
    missing = sorted(set(words) - set(names.values()))
    records = []
    counts = defaultdict(int)
    skipped = []
    for a in data["annotations"]:
        uid = a["image_id"]
        if uid not in ids:
            continue
        word = names[a["category_id"]]
        if word not in maps:
            counts["other_names"] += 1
            continue
        if a["iscrowd"]:
            counts["crowd"] += 1
            continue
        target = polygon(a["segmentation"])
        if target is None:
            skipped.append(a["id"])
            continue
        records.append([uid, a["id"], word, measure(maps[word], target).tolist()])
    assert len(records) == len({r[1] for r in records})
    result = summarize(records, words)
    result.update(
        methods=METHODS,
        columns=COLUMNS,
        instances=len(records),
        test_images=len(ids),
        matched_images=len({r[0] for r in records}),
        excluded=counts,
        skipped=skipped,
        no_category=missing,
    )
    (ROOT / "scores.json").write_text(json.dumps(result, indent=1) + "\n")
    keys = np.array([r[:3] for r in records])
    np.savez_compressed(
        ROOT / "outcomes.npz", keys=keys, values=np.asarray([r[3] for r in records])
    )
    print(len(records), result["matched_images"], counts, len(skipped))
    for g in ("all", "original", "lessons"):
        d = result[g]
        print(g, len(d["terms"]), d["missing"])
        if d["terms"]:
            print(np.array(d["mean"])[:, :, 0].round(5))
            print(
                np.array(d["reduction_vs"])[:, 0, :].round(6),
                d["decoded_over_previous"][0],
            )


if __name__ == "__main__":
    run()
