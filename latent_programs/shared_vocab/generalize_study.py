"""Replay each shape search on identical input, then score with COCO.

This isolates the two independent monochrome paths. Catalog matching, rooms,
the optional RGB wrist rule and the renderer are outside this comparison.
"""

import argparse
import json
import random
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from vocab_evidence.features import unpad

from .catalog import ROOT
from .faces import spans
from .observe import read_image
from .room_rules import Pieces
from .shape_search import refine, selected
from .silhouettes import detect
from .structural_study import (
    CLASSES,
    compare,
    extra_images,
    groups,
    references,
    summarize,
)


def splits():
    prior, study = groups()
    reserved = study["transfer"] + extra_images()
    dev = sorted(
        {
            int(f.name.split("-")[0])
            for f in (ROOT / "cache/inverse_frames").glob("*-frame.rgb.png")
        }
        - set(reserved)
    )
    photos = sorted((ROOT / "cache/contours").glob("[0-9]*.jpg"))
    if len(photos) != 2932:
        raise ValueError("Expected the local 2,932-photo COCO shard")
    random.Random(9301).shuffle(photos)
    fresh = [int(f.stem) for f in photos[:600]]
    confirm = [int(f.stem) for f in photos[600:1000]]
    if len(set(dev + reserved + fresh + confirm)) != 3000:
        raise ValueError("Image groups overlap or are incomplete")
    return {
        "development": dev,
        "reserved": reserved,
        "additional": fresh,
        "confirmation": confirm,
    }, set(map(int, prior))


def image(uid, fresh):
    if fresh:
        img = read_image(ROOT / f"cache/contours/{uid}.jpg")
        scale = 160 / max(img.shape[:2])
        return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return unpad(read_image(ROOT / f"cache/inverse_frames/{uid}-frame.rgb.png"))


def infer(task):
    uid, fresh = task
    cv2.setNumThreads(1)
    gray = cv2.cvtColor(image(uid, fresh), cv2.COLOR_RGB2GRAY)
    items = Pieces(
        np.rint(np.array(gray.shape[1::-1]) * 640 / max(gray.shape)).astype(int)
    )
    detect(gray, items, baseline=True)
    before = list(items.rows)
    stats = {}
    refine(gray, items, 0, stats, experimental=True)
    return uid, (gray.shape, before, items.rows, stats)


def measurements(shape, rows):
    """Apply the same front-to-back ownership convention as frames.outline_encoding."""
    size = np.array(shape[::-1])
    scale = size / np.rint(size * 640 / max(shape))
    owners = np.zeros(shape, "u1")
    for j, (_, q, _) in enumerate(rows):
        cv2.fillPoly(
            owners,
            [np.rint((np.asarray(q) * scale - 0.5) * 256).astype("i4")],
            j + 1,
            shift=8,
        )
    evidence = {}
    for j, (_, _, info) in enumerate(rows):
        y, x = np.where(owners == j + 1)
        evidence[f"/structure/pieces/{j}"] = {
            "rule": info["rule"],
            "spans": spans(y, x) if len(y) else [],
        }
    return {
        "pieces": [r[0] for r in rows],
        "source": {
            "size": size.tolist(),
            "content_box": [0, 0, *size.tolist()],
            "measurements": evidence,
        },
    }


def stages(before, after, stats):
    sizes = np.cumsum(
        [stats[k] for k in ["shoulder_pairs", "direction_matches", "supported_rails"]]
    )
    roots = [j for j, (p, _, _) in enumerate(after) if "parent" not in p]
    existing = len(roots) - sizes[-1]
    assert existing >= 0
    yield "baseline", before
    for group, added in zip(
        ["verified", "shoulders", "directions", "seats"], [0, *sizes], strict=True
    ):
        end = (roots + [len(after)])[existing + added]
        yield group, after[:end]
        if group == "directions":
            yield "selected", selected(after[:end])


def paired(before, after, name):
    """Separate absent proposals, failed localization and successful selection."""
    counts = {"no_proposal": 0, "below_threshold": 0, "gained": 0, "lost": 0, "kept": 0}
    for old, current in zip(before, after, strict=True):
        assert old["id"] == current["id"]
        a, b = old[name], current[name]
        if not b["instances"]:
            continue
        if b["box_hits"]:
            counts["kept" if a["box_hits"] else "gained"] += 1
        else:
            counts["below_threshold" if b["proposals"] else "no_proposal"] += 1
            counts["lost"] += int(bool(a["box_hits"]))
    return counts


def evaluate(split, original, results, refs):
    report = {}
    for name, ids in {**split, "original35": sorted(original)}.items():
        rows = {}
        for uid in ids:
            shape, before, after, stats = results[uid]
            for stage, proposals in stages(before, after, stats):
                source = measurements(shape, proposals)
                details = {n: compare(source, refs[str(uid)], n) for n in CLASSES}
                rows.setdefault(stage, []).append(
                    dict(
                        id=uid,
                        labels=sorted({r[0]["role"] for r in proposals}),
                        **details,
                    )
                )
        report[name] = {
            "summary": {key: summarize(cases) for key, cases in rows.items()},
            "changes": {
                n: paired(rows["baseline"], rows["selected"], n) for n in CLASSES
            },
            "before": rows["baseline"],
            "after": rows["selected"],
        }
    return report


def compact(report):
    return {
        name: {
            k: v
            for k, v in group.items()
            if name == "original35" or k in ("summary", "changes")
        }
        for name, group in report.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--summary", type=Path, help="Optional compact report")
    args = parser.parse_args()
    split, original = splits()
    tasks = [
        (uid, name in ("additional", "confirmation"))
        for name, ids in split.items()
        for uid in ids
    ]
    with Pool(args.jobs) as pool:
        results = dict(pool.imap(infer, tasks))
    truth = references(args.archive, set(results))
    report = evaluate(split, original, results, truth)
    if args.summary:
        args.summary.write_text(
            json.dumps(compact(report), indent=2, allow_nan=False) + "\n"
        )
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
