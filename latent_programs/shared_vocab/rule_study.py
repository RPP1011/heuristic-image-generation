"""Replay identical selectors on frame-only, RGB rule, and reviewed scenes."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from .catalog import ROOT, compact
from .frames import outline_encoding
from .grounding import pointer
from .library import Library
from .observe import Observer, read_image
from .residual import evidence_mask
from .room_rules import grow

NAMES = (
    "chair",
    "person",
    "foliage",
    "left curtain",
    "right curtain",
    "left wall",
    "right wall",
    "watch",
)


def selections(lib, latent, source):
    """Use the actual selector and union visible descendants, exactly as in locate."""
    masks = {}
    answers = {}
    rows = lib.describe(latent)["entities"]
    for query in (*NAMES, "Where is the watch?", "bottle"):
        try:
            row = lib.resolve(latent, query)
        except ValueError as exc:
            if "No entity named" not in str(exc) and "Ambiguous name" not in str(exc):
                raise
            answers[query] = None
            continue
        answers[query] = row["role"]
        ids = {row["id"]}
        mask = np.zeros(source["size"][::-1], bool)
        for item in rows:
            if item.get("parent") in ids:
                ids.add(item["id"])
            if item["id"] in ids and item["kind"] != "content":
                mask |= evidence_mask(
                    source["size"], source["measurements"][pointer(item)]
                )
        masks[query] = mask
    return masks, answers


def overlap(masks, reference):
    return {
        k: round(float((masks[k] & v).sum() / max(1, (masks[k] | v).sum())), 3)
        if k in masks
        else 0
        for k, v in reference.items()
    }


def coco(archive, shape):
    """Reference labels are only read after automatic predictions are complete."""
    import orjson

    names = {1: "person", 63: "chair", 64: "foliage"}
    masks = {name: np.zeros(shape, "u1") for name in names.values()}
    with ZipFile(archive) as z:
        data = orjson.loads(z.read("annotations/instances_train2017.json"))
    for row in data["annotations"]:
        if (
            row["image_id"] != 44138
            or row["iscrowd"]
            or row["category_id"] not in names
        ):
            continue
        for poly in row["segmentation"]:
            xy = np.rint(np.array(poly).reshape(-1, 2) * 16 - 8).astype("i4")
            cv2.fillPoly(masks[names[row["category_id"]]], [xy], 1, shift=4)
    return masks


def checks(rgb, source, version):
    samples = {
        "mirror": rgb[:, ::-1],
        "dimmer": np.uint8(rgb * 0.8),
        "half": cv2.resize(rgb, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
        "gray": cv2.cvtColor(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB),
        "shuffled": np.random.default_rng(42)
        .permutation(rgb.reshape(-1, 3))
        .reshape(rgb.shape),
    }
    for m in source["measurements"].values():
        if m.get("inferred_role") == "wristband":
            mask = grow(evidence_mask(source["size"], m), 1)
            hidden = rgb.copy()
            hidden[mask] = 0
            samples["hide_detected_band"] = hidden
            moved = hidden.copy()
            moved[np.roll(mask, -rgb.shape[1] // 8, axis=1)] = rgb[mask]
            samples["relocate_highlight"] = moved
            break
    results = {}
    for name, photo in samples.items():
        latent, _ = outline_encoding(photo, version, rules=True)
        results[name] = [
            p["role"] for p in latent["structure"].get("pieces", []) if "role" in p
        ]
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--coco", type=Path)
    parser.add_argument("--small", type=Path)
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Check the other 35 cached development photos.",
    )
    args = parser.parse_args()
    lib = Library()
    observer = Observer(lib)
    rgb = read_image(args.photo)
    latent, meta = observer.encode(rgb, evidence=True)
    automatic, answers = selections(lib, latent, meta["source"])
    _, baseline = selections(lib, *outline_encoding(rgb, lib.version))
    result = {
        "rgb_sha256": meta["source"]["rgb_sha256"],
        "compact_bytes": len(compact(latent).encode()),
        "frame_only": baseline,
        "rules": answers,
        "whole_image": meta["global_evidence"],
        "rule_tests": meta.get("rule_tests"),
        "controls": checks(rgb, meta["source"], lib.version),
    }
    if args.small:
        small, trace = observer.encode(read_image(args.small), evidence=True)
        result["small"] = {
            "answers": selections(lib, small, trace["source"])[1],
            "rule_tests": trace.get("rule_tests"),
        }
    if args.sample:
        from .room_study import sample

        result["other_rule_detections"] = {}
        for group in sample():
            for uid in group:
                if uid == 44138:
                    continue
                photo = read_image(ROOT / f"cache/inverse_frames/{uid}-frame.rgb.png")
                alt, _ = outline_encoding(photo, lib.version, rules=True)
                result["other_rule_detections"][uid] = [
                    p["role"] for p in alt["structure"].get("pieces", []) if "role" in p
                ]
    guide = json.loads((ROOT / "run/shared_vocab/44138_room.json").read_bytes())
    reference, result["reviewed"] = selections(
        lib, *outline_encoding(rgb, lib.version, guide)
    )
    result["reviewed_iou"] = overlap(automatic, reference)
    if args.coco:
        result["coco_iou"] = overlap(automatic, coco(args.coco, rgb.shape[:2]))
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
