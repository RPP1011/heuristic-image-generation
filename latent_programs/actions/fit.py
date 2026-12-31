"""Fit placement rules on human-annotated action links and cache quantized actors."""

import argparse
import hashlib
import json
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from actions.rules import features, learn
from codec import heldout
from fetch import fetch
from regions.fit import ARCHIVE, quality, tokenize
from regions.sources import ZIP

INDEX = Path("run/action_rules.json")
BANK = Path("cache/actions/actors.npz")
VC = "vcoco_train.json"
VHASH = "2267afe7adc0a6c3e8ac90fb35f6d3a5bd5cd3c7edebf0622d0cbb7a67fddf19"
URL = "https://raw.githubusercontent.com/s-gupta/v-coco/489cc4db74f2f10ab4b134f67da3874afbf245ab/data/vcoco/"


def source():
    Path("data").mkdir(exist_ok=True)
    for name, url, expected in [
        (VC, URL + VC, VHASH),
        (
            ZIP,
            "https://s3.amazonaws.com/images.cocodataset.org/annotations/" + ZIP,
            ARCHIVE,
        ),
    ]:
        fetch((name, url))
        if hashlib.sha256((Path("data") / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Source digest mismatch")
    verbs = json.loads((Path("data") / VC).read_bytes())
    with zipfile.ZipFile(Path("data") / ZIP) as f:
        keypoints = {
            p["id"]: p["keypoints"]
            for p in json.loads(f.read("annotations/person_keypoints_train2017.json"))[
                "annotations"
            ]
        }
        meta = json.loads(f.read("annotations/instances_train2017.json"))
    photos = {i["id"]: i for i in meta["images"]}
    annotations = {a["id"]: a for a in meta["annotations"]}
    names = {c["id"]: c["name"] for c in meta["categories"]}
    rows = []
    for verb in verbs:
        roles = verb["role_name"]
        ids = np.array(verb["role_object_id"]).reshape(len(roles), -1).T
        assert roles[0] == "agent" and np.array_equal(ids[:, 0], verb["ann_id"])
        for i, positive in enumerate(verb["label"]):
            if positive != 1:
                continue
            actor = verb["ann_id"][i]
            photo = verb["image_id"][i]
            a = annotations[actor]
            assert a["image_id"] == photo and names[a["category_id"]] == "person"
            x, y, w, h = a["bbox"]
            if min(w, h) <= 0:
                continue
            pose = np.array(keypoints.get(actor, [0] * 51), float).reshape(17, 3)
            pose[:, :2] = (pose[:, :2] - [x, y]) / [w, h]
            pose[pose[:, 2] == 0] = 0
            for role, target in zip(roles[1:], ids[i, 1:]):
                if not target:
                    continue
                b = annotations[target]
                assert b["image_id"] == photo
                u, v, s, t = b["bbox"]
                rows.append(
                    {
                        "action": verb["action_name"],
                        "role": role,
                        "object": names[b["category_id"]],
                        "image": photo,
                        "actor": actor,
                        "target": int(target),
                        "pose": pose,
                        "aspect": w / h,
                        "features": features(pose, w / h),
                        "center": np.array(
                            [u + s / 2 - x - w / 2, v + t / 2 - y - h / 2]
                        )
                        / max(w, h),
                        "scale": max(s, t) / max(w, h),
                    }
                )
    return rows, photos, annotations


def train(rows, photos, annotations):
    actors = defaultdict(dict)
    groups = defaultdict(list)
    names = defaultdict(Counter)
    for r in rows:
        a = annotations[r["actor"]]
        im = photos[r["image"]]
        key = r["action"] + "/" + r["role"]
        groups[key].append(r)
        names[key][r["object"]] += 1
        if im["license"] not in (4, 7, 9, 10) or a["iscrowd"] or not a["segmentation"]:
            continue
        score = quality(a, im)
        count = np.count_nonzero(r["pose"][:, 2])
        if score and count >= 4:
            actors[key][r["actor"]] = (score * (count / 17) ** 1.4, r)
    library = {}
    rules = {}
    for key, group in sorted(groups.items()):
        picks = []
        seen = set()
        for q, r in sorted(actors[key].values(), key=lambda v: (-v[0], v[1]["actor"])):
            im = photos[r["image"]]
            if im["id"] in seen:
                continue
            seen.add(im["id"])
            k = str(r["actor"])
            library[k] = {
                "image": im["id"],
                "file": im["file_name"],
                "license": im["license"],
                "url": im["flickr_url"],
                "quality": round(q, 5),
                "aspect": r["aspect"],
                "pose": r["pose"].round(7).tolist(),
            }
            picks.append(k)
            if len(picks) >= 8:
                break
        rules[key] = {
            **learn(group),
            "objects": dict(sorted(names[key].items())),
            "actors": picks,
        }
    return {
        "actions": rules,
        "library": library,
        "vcoco_sha256": VHASH,
        "coco_sha256": ARCHIVE,
    }


def cache(index, photos, annotations):
    library = index["library"]

    def job(item):
        name = item["file"]
        fetch(
            (name, "https://s3.amazonaws.com/images.cocodataset.org/train2017/" + name)
        )

    unique = {v["image"]: v for v in library.values()}
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(job, unique.values()))
    arrays = {}
    book = np.load("run/book.npy")
    for k, r in library.items():
        photo = photos[r["image"]]
        a = annotations[int(k)]
        assert (
            not heldout(r["image"])
            and a["image_id"] == r["image"]
            and photo["license"] in (4, 7, 9, 10)
        )
        with Image.open(Path("data") / r["file"]) as im:
            assert im.size == (photo["width"], photo["height"])
            arrays["c" + k], arrays["m" + k] = tokenize(im.convert("RGB"), a, book)
    np.savez_compressed(BANK, **arrays)
    print("bank", BANK.stat().st_size, hashlib.sha256(BANK.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--materialize", action="store_true")
    parser.add_argument("--index-only", action="store_true")
    args = parser.parse_args()
    BANK.parent.mkdir(parents=True, exist_ok=True)
    rows, photos, annotations = source()
    if len(rows) != 6408:
        raise ValueError("Unexpected role coverage")
    fitrows = [r for r in rows if not heldout(r["image"])]
    if args.materialize:
        index = json.loads(INDEX.read_text())
    else:
        index = train(fitrows, photos, annotations)
        INDEX.write_text(json.dumps(index, indent=2) + "\n")
    print(
        len(fitrows),
        "fit links",
        len(index["library"]),
        "actors",
        len(index["actions"]),
        "rules",
    )
    if not args.index_only:
        cache(index, photos, annotations)
