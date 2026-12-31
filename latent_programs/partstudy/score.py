"""Score frozen ellipse unions on the profiles splits. Evaluation reads local archives only."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import orjson

from discovery.hidden import interval
from knowledge.fetch import ROOT as ARCHIVES
from knowledge.fetch import digest
from profiles.data import ROOT as PROFILES
from profiles.lvis import DIGEST as LVIS_SHA
from profiles.lvis import aliases, exclude
from profiles.model import N
from profiles.score import measure, polygon
from quality.data import sources, targets

ROOT = Path("run/partstudy")
METHODS = ["full", "exchange", "first", "shared", "raw"]
COCO_SHA = "113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268"
SPLIT_SHA = "f8c3b0b60cfe2f7c805742b87ab404f401d9f4a454fa3ab127b0952c41c7160a"
SEED = 734721
AA = 4


def require(condition, message):
    if not condition:
        raise ValueError(message)


def raster(parts):
    """Return full and first-part coverages. The y axis points down the canvas."""
    parts = np.asarray(parts, dtype=float)
    require(parts.ndim == 2 and parts.shape[1] == 5 and len(parts), "Malformed parts")
    require(np.isfinite(parts).all() and (parts[:, 2:4] > 0).all(), "Invalid ellipse")
    require(((parts[:, :2] >= 0) & (parts[:, :2] <= N)).all(), "Center outside canvas")
    u = (np.arange(AA * N) + 0.5) / AA
    union = np.zeros((len(u), len(u)), dtype=bool)
    for i, (cx, cy, rx, ry, angle) in enumerate(parts):
        theta = np.deg2rad(angle)
        c, s = np.cos(theta), np.sin(theta)
        x, y = u - cx, u[:, None] - cy
        # Undo the clockwise rotation before evaluating this implicit ellipse.
        union |= ((c * x + s * y) / rx) ** 2 + ((c * y - s * x) / ry) ** 2 <= 1
        if i == 0:
            first = union.reshape(N, AA, N, AA).mean((1, 3))
    return union.reshape(N, AA, N, AA).mean((1, 3)), first


def forecasts():
    spec = targets()
    data = json.loads((ROOT / "library.json").read_bytes())
    words = data["words"]
    require(words == spec["words"] + list(spec["lessons"]), "Wrong vocabulary or order")
    require(len(set(words)) == 80 and len(spec["words"]) == 64, "Expected 64 + 16 words")
    require(set(data["programs"]) == set(words), "Missing or additional programs")
    require(data["size"] == N, "Coordinate frame differs")
    train = set(spec["train"])
    original = json.loads(Path("run/recurrence/fit-scores.json").read_bytes())
    predictions = []
    for w in words:
        row = data["programs"][w]
        ids = row["ids"]
        if w in spec["lessons"]:
            allowed = set(spec["lessons"][w])
            require(len(allowed) == 8 and not allowed & train, "Inconsistent lessons")
        else:
            allowed = set(original[w])
            require(allowed <= train, "Unexpected original training split")
        require(ids and len(ids) == len(set(ids)), f"Missing or repeated sources for {w}")
        require(set(ids) == allowed, f"Training sources changed for {w}")
        require(len(row["parts"]) <= 8, "Too many parts")
        predictions.append(raster(row["parts"]))
    full, first = np.stack(predictions, axis=1)
    with np.load(ROOT / "control.npz", allow_pickle=False) as control:
        if "words" in control:
            require(control["words"].tolist() == words, "Raw word order differs")
        raw = control["mean"].astype(float)
    require(raw.shape == full.shape, "Raw mean shape differs")
    require(((raw >= 0) & (raw <= 1)).all(), "Invalid raw mean")
    # As in profiles.predict, exchange on the complete lists before masking
    # missing categories. Never move a lesson into an original word's slot.
    exchange = np.concatenate([np.roll(v, -1, axis=0) for v in (full[:64], full[64:])])
    shared = np.broadcast_to(full[:64].mean(0), full.shape)
    maps = np.stack([full, exchange, first, shared, raw], axis=1)
    return dict(zip(words, maps, strict=True))


def summarize(byword, words):
    """Average within (word, image), then over photos, then over covered words."""
    terms = {}
    for w in words:
        photos = byword.get(w)
        if not photos:
            continue
        x = np.mean([np.mean(rows, axis=0) for rows in photos.values()], axis=0)
        terms[w] = {
            "photos": len(photos),
            "instances": sum(map(len, photos.values())),
            "mean": dict(zip(METHODS, x.tolist(), strict=True)),
            "gain": dict(zip(METHODS[1:], (x[0] - x[1:]).tolist(), strict=True)),
        }
    out = {
        "vocabulary": len(words),
        "coverage": len(terms),
        "missing": [w for w in words if w not in terms],
        "photos": len({uid for w in terms for uid in byword[w]}),
        "instances": sum(t["instances"] for t in terms.values()),
        "mean": {},
        "gain": {},
        "terms": terms,
    }
    if terms:
        x = np.array([[term["mean"][m] for m in METHODS] for term in terms.values()])
        # Each resample selects whole word rows, including every control.
        out["mean"] = dict(zip(METHODS, interval(x, SEED), strict=True))
        gains = interval(x[:, :1] - x[:, 1:], SEED)
        out["gain"] = dict(zip(METHODS[1:], gains, strict=True))
        out["word_transfer"] = all(out["gain"][m][1] > 0 for m in ("exchange", "shared"))
        out["decomposition_gain"] = all(out["gain"][m][1] > 0 for m in ("first", "raw"))
    return out


def profiles_ids():
    path = PROFILES / "split.json"
    require(digest(path) == SPLIT_SHA, "Changed profiles split")
    split = json.loads(path.read_bytes())
    ids = set(map(int, split["test_ids"]))
    require(split["shard"] == 15 and len(ids) == len(split["test_ids"]), "Bad COCO IDs")
    require(ids.isdisjoint(map(int, sources())), "COCO overlaps training or lessons")
    return ids


def evaluate(dataset, maps, coco):
    words = list(maps)
    if dataset == "coco":
        path = ARCHIVES / "annotations.zip"
        member, expected = "annotations/instances_train2017.json", COCO_SHA
    else:
        path = ARCHIVES / "lvis_v1_val.json.zip"
        member, expected = "lvis_v1_val.json", LVIS_SHA
    require(digest(path) == expected, f"Unexpected {dataset} archive")
    with ZipFile(path) as archive:
        data = orjson.loads(archive.read(member))

    categories = data["categories"]
    if dataset == "coco":
        ids = {im["id"]: im["id"] for im in data["images"]}
        eligible = coco
        names = {c["id"]: c["name"] for c in categories if c["name"] in maps}
        pairs = {w: w for w in names.values()}
        ambiguous = {}
    else:
        ids = {im["id"]: int(Path(im["coco_url"]).stem) for im in data["images"]}
        names, pairs, ambiguous = aliases(categories, words)
        eligible = set(ids.values()) - exclude()
        require(eligible.isdisjoint(coco), "LVIS overlaps COCO test images")
        require(eligible.isdisjoint(map(int, sources())), "LVIS overlaps training or lessons")
    require(len(ids) == len(data["images"]) == len(set(ids.values())), "Duplicate image IDs")
    require(eligible and eligible <= set(ids.values()), "Bad evaluation image IDs")

    byword = defaultdict(lambda: defaultdict(list))
    omitted = Counter()
    seen = set()
    for ann in data["annotations"]:
        uid = ids[ann["image_id"]]
        if uid not in eligible:
            if dataset == "lvis":
                omitted["overlap"] += 1
            continue
        word = names.get(ann["category_id"])
        if word is None:
            omitted["unmatched"] += 1
            continue
        if ann.get("iscrowd"):
            omitted["crowd"] += 1
            continue
        target = polygon(ann["segmentation"])
        if target is None:
            omitted["invalid"] += 1
            continue
        require(ann["id"] not in seen, "Duplicate matched annotation")
        seen.add(ann["id"])
        # profiles.score.measure thresholds both coverages at >= 0.5.
        scores = measure(maps[word], target)[:, 2]
        byword[word][uid].append(scores)

    report = {
        "all": summarize(byword, words),
        "original": summarize(byword, words[:64]),
        "lessons": summarize(byword, words[64:]),
    }
    require(len(seen) == report["all"]["instances"], "Lost scored instances")
    report.update(
        dataset=dataset,
        archive=path.name,
        digest=expected,
        metric="binary IoU, coverage >= 0.5",
        methods=METHODS,
        intervals=["mean", "p2.5", "p97.5"],
        bootstrap={"unit": "word", "resamples": 4000, "seed": SEED},
        gain_definition="full minus each alternative, paired by word",
        test_images=len(eligible),
        matched_images=report["all"]["photos"],
        overlap=len(ids) - len(eligible) if dataset == "lvis" else 0,
        instances=len(seen),
        excluded=dict(omitted),
        categories=pairs,
        ambiguous=ambiguous,
        no_category=sorted(set(words) - set(names.values())),
    )
    return report


def run():
    cv2.setNumThreads(1)
    files = [ROOT / "library.json", ROOT / "control.npz", PROFILES / "split.json"]
    checksums = {str(path): digest(path) for path in files}
    maps = forecasts()
    coco = profiles_ids()
    for dataset in ["coco", "lvis"]:
        result = evaluate(dataset, maps, coco)
        require(checksums == {str(p): digest(p) for p in files}, "Forecast inputs changed")
        result["inputs"] = checksums
        text = json.dumps(result, allow_nan=False, indent=1) + "\n"
        (ROOT / (dataset + ".json")).write_text(text)
        print(dataset, result["matched_images"], result["instances"])
        for name in ("all", "original", "lessons"):
            d = result[name]
            print(name, d["coverage"], d["mean"], d["gain"], flush=True)


if __name__ == "__main__":
    run()
