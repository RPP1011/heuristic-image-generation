"""Test the limits of unnamed outline search. No matches here earn label credit."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from .catalog import DEFAULT, ROOT
from .coverage_study import latent
from .crowd_review import decode
from .replay_labels import project
from .review_parts import compare, mask
from .structural_study import assignment, rectangle, reference_masks


def matrices(estimated, targets):
    """Box and occupied-area IoU before naming. Keep competing shapes separate."""
    n, m = len(estimated), len(targets)
    scores = np.zeros((n, m))
    if not n or not m:
        return scores.copy(), scores
    a = np.array([rectangle(v) for v in estimated])[:, None, :]
    b = np.array([v[0] for v in targets])[None, :, :]
    intersection = np.maximum(
        0, np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2])
    ).prod(-1)
    union = (
        (a[..., 2:] - a[..., :2]).prod(-1)
        + (b[..., 2:] - b[..., :2]).prod(-1)
        - intersection
    )
    boxes = intersection / np.maximum(1, union)
    counts = np.array([v.sum() for v in estimated], dtype=int)
    for j, (_, target) in enumerate(targets):
        size = int(target.sum())
        for i in np.flatnonzero((counts * 2 >= size) & (counts <= size * 2)):
            shared = np.count_nonzero(estimated[i] & target)
            scores[i, j] = shared / max(1, counts[i] + size - shared)
    return boxes, scores


def experiments(estimated, targets):
    """The foil has identical per-frame proposal count, size and complexity."""
    results = {}
    for key, guesses in [
        ("aligned", estimated),
        ("half_turn", [v[::-1, ::-1] for v in estimated]),
    ]:
        for metric, weights in zip(
            ("box", "mask"), matrices(guesses, targets), strict=True
        ):
            pairs = assignment(weights)
            results[key + "_" + metric] = [
                [i, j, round(float(weights[i, j]), 4)] for i, j in pairs
            ]
            if key == "aligned":
                results["first_ten_" + metric] = [
                    [i, j, round(float(weights[i, j]), 4)]
                    for i, j in assignment(weights[:10])
                ]
    return results


def regions(ref, size):
    """References stay in the evaluator. Keep individual and group targets apart."""
    members = defaultdict(list)
    groups = []
    for r in ref["categories"]:
        if r["iscrowd"]:
            support = (
                cv2.resize(
                    decode(r["segmentation"]).astype("f"),
                    tuple(size),
                    interpolation=cv2.INTER_AREA,
                )
                >= 0.5
            )
            groups.append((r["id"], (rectangle(support), support)))
        else:
            members[r["category_id"]].append(r["id"])
    people_and_objects = []
    for cid, ids in members.items():
        for instance, (box, support, _) in zip(
            ids, reference_masks(ref, size[::-1], cid), strict=True
        ):
            people_and_objects.append((instance, (box, support)))
    return people_and_objects, groups


def breakdown(folder, out, summary):
    """Compare the unnamed and named routes by individual identity after scoring."""
    records = {r["id"]: r for r in map(json.loads, (folder / "errors.jsonl").open())}
    groups = defaultdict(Counter)
    by_class = defaultdict(Counter)
    with (out / "scores.jsonl").open() as f:
        for q in map(json.loads, f):
            i = q["id"]
            block = q["individual"]
            r = records[i]
            labels = r["after"]["labels"]
            seen = {d.get("mask") for d in r["after"]["detections"] if "mask" in d}
            found = {block["ids"][j] for _, j, _ in block["aligned_mask"]}
            foil = {block["ids"][j] for _, j, _ in block["half_turn_mask"]}
            names = r["expected"]
            if set(block["ids"]) != set(map(int, names)):
                raise ValueError("Inventory mismatch")
            for k in block["ids"]:
                by_class[names[str(k)]].update(
                    targets=1,
                    automatic=int(k in seen),
                    aligned=int(k in found),
                    rotated=int(k in foil),
                    missed_with_outline=int(k in found - seen),
                )
            for k in ["all", "blank" if not labels else "named"]:
                groups[k].update(
                    photos=1,
                    with_outline=int(bool(found)),
                    with_new_outline=int(bool(found - seen)),
                    both=len(seen & found),
                    automatic_only=len(seen - found),
                    outline_only=len(found - seen),
                    neither=len(names) - len(seen | found),
                    group_frames=int("group" in q),
                )
    summary["by_class"] = dict(sorted(by_class.items()))
    summary["overlap"] = groups


def evaluate(folder, bank, refs, out):
    annotations = json.loads(
        (ROOT / "run/shared_vocab/scene_notes35.json").read_bytes()
    )
    extra = json.loads((ROOT / "run/shared_vocab/omissions24.json").read_bytes())
    if annotations.keys() & extra.keys():
        raise ValueError("Review samples must be disjoint")
    version = json.loads(DEFAULT.read_bytes())["version"]
    totals = defaultdict(Counter)
    by_name = defaultdict(Counter)
    samples = {}
    inventory = {
        str(r["id"]): r for r in map(json.loads, (folder / "queue.jsonl").open())
    }
    count = 0
    out.mkdir(parents=True, exist_ok=True)
    with (
        ZipFile(folder / "automatic.zip") as z,
        bank.open() as f,
        (out / "scores.jsonl").open("w") as log,
    ):
        for uid, size, paths in map(json.loads, f):
            key = str(uid)
            row = inventory.pop(key)
            trace = json.loads(z.read(f"{uid}/rules.json"))
            if trace["size"] != size:
                raise ValueError("Different viewport")
            record = [
                ({"form": "panel"}, np.array(coords).reshape(-1, 2) + 0.5, "edge")
                for _, _, coords in paths
            ]
            scene = latent(size, record, version)
            proposals = [mask(size, q) for _, q, _ in project(scene, size)]
            single, crowd = regions(refs[key], size)
            labels = [("individual", single)]
            if crowd:
                labels.append(("group", crowd))
            notes = annotations.get(key, extra.get(key))
            if notes:
                name = "original35" if key in annotations else "omissions24"
                pieces = json.loads(z.read(f"{uid}/latent.json"))["structure"].get(
                    "pieces", []
                )
                samples[key] = {
                    "sample": name,
                    "semantic": compare(pieces, trace, notes),
                    "scene": scene,
                }
                marks = [mask(size, q) for _, _, q, *_ in notes]
                labels.append(
                    (name, [(k, (rectangle(v), v)) for k, v in enumerate(marks)])
                )
            scores = {"id": uid, "count": len(paths)}
            for name, entries in labels:
                ids = [idx for idx, _ in entries]
                measures = experiments(proposals, [r for _, r in entries])
                counts = {metric: len(matches) for metric, matches in measures.items()}
                counts.update(photos=1, targets=len(ids), proposals=len(paths))
                totals[name].update(counts)
                if name == "individual":
                    if row["blank"]:
                        totals["blank"].update(counts)
                    if row["original35"]:
                        totals["development35"].update(counts)
                if name in ("original35", "omissions24"):
                    samples[key]["geometry"] = measures
                    for j, (role, kind, *_) in enumerate(notes):
                        category = (
                            "original35/" + role
                            if name == "original35"
                            else "omissions24/" + kind
                        )
                        by_name[category].update(
                            targets=1,
                            **{
                                m: int(any(j == k for _, k, _ in pairs))
                                for m, pairs in measures.items()
                            },
                        )
                scores[name] = {"ids": ids, **measures}
            print(json.dumps(scores, separators=(",", ":")), file=log)
            count += 1
            if count % 1000 == 0:
                print(count, flush=True)
    if inventory:
        raise ValueError("Incomplete replay")
    summary = {
        "totals": totals,
        "by_review": by_name,
        "scope": "Class-blind oracle assignments to isolated candidate shapes after quantization. No predicted names or visible layered masks.",
    }
    breakdown(folder, out, summary)
    for name, data in [("outline_summary", summary), ("review", samples)]:
        (out / (name + ".json")).write_text(json.dumps(data, indent=2) + "\n")
    print(dict(totals))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "bank", "refs", "out"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    evaluate(args.folder, args.bank, json.loads(args.refs.read_bytes()), args.out)
