"""Evaluate the automatic chair and person proposals. Read annotations only after inference."""

import argparse
import json
import random
from multiprocessing import Pool
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .catalog import ROOT
from .frames import outline_encoding
from .library import Library
from .observe import Observer, read_image
from .residual import evidence_mask

CLASSES = {"person": 1, "chair": 62}


def groups():
    prior = json.loads((ROOT / "run/shared_vocab/44138_rules.json").read_bytes())[
        "other_rule_detections"
    ]
    records = json.loads((ROOT / "run/shared_vocab/photos.json").read_bytes())
    rest = sorted({row["uid"] for row in records} - set(map(int, prior)) - {44138})
    random.Random(601).shuffle(rest)
    return prior, {
        "initially_empty": [int(i) for i, labels in prior.items() if not labels],
        "other_development": [int(i) for i, labels in prior.items() if labels],
        "error_analysis": rest[:100],
        "transfer": rest[100:],
    }


def extra_images():
    """Exclude the entire first study and the exploratory seat experiment."""
    inventory = {
        int(f.name.split("-")[0])
        for f in (ROOT / "cache/inverse_frames").glob("*-frame.rgb.png")
    }
    used = {
        r["uid"]
        for r in json.loads((ROOT / "run/shared_vocab/photos.json").read_bytes())
    }
    deck = sorted(inventory - used)
    if len(deck) != 1642:
        raise ValueError("Extended comparison requires the original 2,000-frame cache")
    random.Random(125).shuffle(deck)
    return deck[500:]


def setup():
    global observer
    cv2.setNumThreads(1)
    observer = Observer(Library())


def infer(task):
    uid, full = task
    photo = read_image(ROOT / f"cache/inverse_frames/{uid}-frame.rgb.png")
    if full:
        z, meta = observer.encode(photo, evidence=True)
        src = meta["source"]
        labels = list(meta["global_evidence"]["labels"])
    else:
        z, src = outline_encoding(photo, observer.library.version, rules=True)
        labels = [r["role"] for r in z["structure"].get("pieces", []) if "role" in r]
    return uid, {
        "pieces": z["structure"].get("pieces", []),
        "test": (meta if full else src).get("rule_tests", {}),
        "latent": z if full else None,
        "labels": labels,
        "source": {
            k: src[k] for k in ["size", "content_box", "rgb_sha256", "measurements"]
        },
    }


def references(archive, ids, *, categories=None):
    import orjson

    if categories is None:
        categories = CLASSES.values()

    with ZipFile(archive) as z:
        data = orjson.loads(z.read("annotations/instances_train2017.json"))
    records = {
        str(row["id"]): {"size": [row["width"], row["height"]], "categories": []}
        for row in data["images"]
        if row["id"] in ids
    }
    for row in data["annotations"]:
        if row["image_id"] in ids and row["category_id"] in categories:
            records[str(row["image_id"])]["categories"].append(row)
    return records


def predicted(row, name):
    """Union the visible spans for a root and its attached pieces, inside the unpadded image."""
    src = row["source"]
    x, y, r, b = src["content_box"]
    owners = {}
    found = []
    for j, part in enumerate(row["pieces"]):
        path = f"/structure/pieces/{j}"
        measurement = src["measurements"][path]
        if part.get("role") == name:
            owners[j] = len(found)
            found.append((np.zeros((b - y, r - x), bool), measurement["rule"]))
        elif part.get("parent") in owners:
            owners[j] = owners[part["parent"]]
        if j in owners:
            mask, _ = found[owners[j]]
            mask |= evidence_mask(src["size"], measurement)[y:b, x:r]
    return found


def reference_masks(ref, shape, name):
    h, w = shape
    scale = np.array([w, h]) / ref["size"]
    category = CLASSES[name] if isinstance(name, str) else name
    for obj in ref["categories"]:
        if obj["category_id"] != category or obj["iscrowd"]:
            continue
        mask = np.zeros(shape, "u1")
        for path in obj["segmentation"]:
            pts = np.array(path).reshape(-1, 2) * scale
            cv2.fillPoly(mask, [np.rint((pts - 0.5) * 16).astype("i4")], 1, shift=4)
        x, y, u, v = obj["bbox"] * np.tile(scale, 2)
        yield (
            np.array([x, y, x + u, y + v]),
            mask.astype(bool),
            obj["area"] / np.prod(ref["size"]),
        )


def rectangle(mask):
    x, y, w, h = cv2.boundingRect(mask.astype("u1"))
    return np.array([x, y, x + w, y + h])


def box_iou(a, b):
    inter = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    union = (a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - inter
    return inter / max(1, union)


def assignment(matrix):
    """Maximize count above threshold before breaking ties by IoU."""
    hits = matrix >= 0.5
    i, j = linear_sum_assignment(-hits.astype(float) - matrix / (1 + min(matrix.shape)))
    return [(int(a), int(b)) for a, b in zip(i, j, strict=True) if hits[a, b]]


def matches(matrix):
    return len(assignment(matrix))


def compare(row, ref, name):
    x, y, r, b = row["source"]["content_box"]
    actual = list(reference_masks(ref, (b - y, r - x), name))
    proposals = predicted(row, name)
    box = np.zeros((len(proposals), len(actual)))
    mask = np.zeros_like(box)
    details = []
    for i, (a, rule) in enumerate(proposals):
        bounds = rectangle(a)
        for j, (bb, m, _) in enumerate(actual):
            box[i, j] = box_iou(bounds, bb)
            mask[i, j] = (a & m).sum() / max(1, (a | m).sum())
        details.append(
            {
                "rule": rule,
                "box": bounds.tolist(),
                "best_box_iou": round(float(box[i].max(initial=0)), 4),
                "best_mask_iou": round(float(mask[i].max(initial=0)), 4),
            }
        )
    return {
        "instances": len(actual),
        "area_fraction": round(float(sum(a for _, _, a in actual)), 5),
        "box_hits": matches(box),
        "mask_hits": matches(mask),
        "proposals": details,
    }


def tally(cases, name):
    rows = [c[name] for c in cases]
    large = [r for r in rows if r["area_fraction"] > 0.025]
    return {
        "positive_images": sum(r["instances"] > 0 for r in rows),
        "images_with_proposal": sum(bool(r["proposals"]) for r in rows),
        "images_with_box_hit": sum(r["box_hits"] > 0 for r in rows),
        "images_with_mask_hit": sum(r["mask_hits"] > 0 for r in rows),
        "above_2_5_percent": len(large),
        "above_2_5_with_box_hit": sum(r["box_hits"] > 0 for r in large),
        "instances": sum(r["instances"] for r in rows),
        "predictions": sum(len(r["proposals"]) for r in rows),
        "box_hits": sum(r["box_hits"] for r in rows),
        "mask_hits": sum(r["mask_hits"] for r in rows),
    }


def summarize(cases):
    return dict(
        images=len(cases),
        images_no_labels=sum(not c["labels"] for c in cases),
        images_with_box_hit=sum(any(c[n]["box_hits"] for n in CLASSES) for c in cases),
        images_with_mask_hit=sum(
            any(c[n]["mask_hits"] for n in CLASSES) for c in cases
        ),
        **{n: tally(cases, n) for n in CLASSES},
    )


def replay_missing(lib, latent, ref, name):
    """Diagnostic only. Add one named reference box and repeat the exact same selector."""
    candidates = [
        o
        for o in ref["categories"]
        if o["category_id"] == CLASSES[name] and not o["iscrowd"]
    ]
    obj = max(candidates, key=lambda o: o["area"])
    x, y, w, h = obj["bbox"]
    size = np.array(ref["size"])
    box = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
    outline = np.rint(128 + (box - size / 2) * 256 / max(size)).clip(0, 256).astype(int)
    injected = {"role": name, "form": "panel", "outline": outline.ravel().tolist()}
    structure = latent["structure"]
    corrected = {
        **latent,
        "structure": {**structure, "pieces": [*structure.get("pieces", []), injected]},
    }

    def query(z):
        try:
            return lib.resolve(z, name).get("role")
        except ValueError as e:
            if "No entity named" in str(e):
                return None
            raise

    return {
        "selector": name,
        "automatic": query(latent),
        "one_named_reference_box": query(corrected),
    }


def evaluate(before, splits, results, truth):
    report = {
        "method": "35 development photos via Observer.encode. All other groups use the rules-only selector. No external models. COCO train2017 categories 1 and 62, all non-crowd instances, no area filter. Bounding boxes and visible source masks each matched one-to-one at IoU >= 0.5. All masks include attached parts. Scores measure the encoder before rounding the latent.",
        "baseline": "44138_rules.json other_rule_detections",
        "summary": {},
        "cases": {},
    }
    lib = Library()
    for split, ids in splits.items():
        cases = []
        for uid in ids:
            row = results[uid]
            case = {
                "id": uid,
                "labels": sorted(set(row["labels"])),
                **{n: compare(row, truth[str(uid)], n) for n in CLASSES},
            }
            if str(uid) in before:
                case["before"] = before[str(uid)]
                case["tests"] = row["test"].get("shapes", {})
                if not case["labels"]:
                    case["selector_controls"] = [
                        replay_missing(lib, row["latent"], truth[str(uid)], n)
                        for n in CLASSES
                        if case[n]["instances"]
                    ]
            cases.append(case)
        report["summary"][split] = summarize(cases)
        report["cases"][split] = cases
    report["summary"]["development"] = summarize(
        report["cases"]["initially_empty"] + report["cases"]["other_development"]
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("coco", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument(
        "--extended",
        action="store_true",
        help="Also run rules on the 1,142 remaining frames",
    )
    args = parser.parse_args()
    prior, splits = groups()
    if args.extended:
        splits["extended"] = extra_images()
    tasks = [(uid, str(uid) in prior) for ids in splits.values() for uid in ids]
    with Pool(args.jobs, initializer=setup) as pool:
        results = dict(pool.imap(infer, tasks))
    truth = references(args.coco, set(results))
    report = evaluate(prior, splits, results, truth)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
