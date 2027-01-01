"""Full local inventory. Keep the perception pass independent from annotation scoring.

Run from latent_programs with the local caches. Inference sees unpadded RGB
only. Score the automatic structural path, not the catalog or reviewed guides.
"""

import argparse
import json
from collections import Counter
from itertools import pairwise
from multiprocessing import Pool
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np

from .catalog import DEFAULT
from .frames import detect
from .generalize_study import image, measurements
from .label_targets import categories, inventory
from .object_shapes import (
    RULES,
    SPINDLE_RULE,
    duplicate_chair,
    duplicate_person,
    enabled,
    layer,
    search,
)
from .quantize_outline import encode as encode_outline
from .room_rules import Pieces, segment
from .structural_study import (
    assignment,
    box_iou,
    predicted,
    rectangle,
    reference_masks,
    references,
)


def infer(task):
    uid, fresh = task
    cv2.setNumThreads(1)
    rgb = image(uid, fresh)
    base, _ = segment(rgb, detect(rgb), baseline=True)
    size = np.array(rgb.shape[1::-1])
    added = Pieces(size * 4)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    peaks = []
    search(gray, added, RULES, head_peaks=peaks)
    record = {
        "id": uid,
        "size": size.tolist(),
        "before": [[part, q.round(4).tolist(), info["rule"]] for part, q, info in base],
        "tested": [
            [part, (q / 4).tolist(), info["rule"]] for part, q, info in added.rows
        ],
    }
    fine = source = None
    if fresh:
        from .catalog import ROOT
        from .observe import read_image

        # Only this shard has the original image. Score the resulting geometry
        # in the same coordinate system as the fixed-size baseline.
        source = read_image(ROOT / f"cache/contours/{uid}.jpg")
        fine = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
    from . import (
        bezel_shape,
        census_shape,
        cluster_shape,
        exterior_shape,
        figure_shape,
        flight_shape,
        lineup_shape,
        motorcar_shape,
        near_shape,
        plane_shape,
        span_shape,
        tableware_shape,
        terrain_shape,
    )

    result = contextualize(record, gray, peaks=peaks, fine=fine, source=source)
    result = support(result, terrain_shape.detect(gray))
    result = devices(result, bezel_shape.select(gray, bezel_shape.candidates(gray)))
    result = foreground(result, cluster_shape.detect(gray, rgb))
    rows = combine(result, "after")
    found = near_shape.detect(gray, fine, rows, np.asarray(result["size"]))
    result = local_people(result, found)
    result = objects(result, lineup_shape.detect(gray))
    result = planes(result, plane_shape.detect(gray))
    result = spans(result, span_shape.detect(gray))
    full = source if source is not None else rgb
    bodies, gait_scan = figure_shape.scan(full)
    result = walkers(result, bodies)
    result = vehicles(result, motorcar_shape.detect(full, gray))
    result = exterior(result, exterior_shape.detect(rgb, gray))
    result = tableware(result, tableware_shape.detect(gray))
    from . import scene_checks

    fine_peaks = census_shape.scan(full, gray.shape)
    result = census(result, census_shape.select(full, gray.shape, fine_peaks))
    result = in_flight(result, flight_shape.detect(gray, full))
    rows = combine(result, "after")
    revised = scene_checks.refine(
        rows, np.asarray(result["size"]), gray, full, fine_peaks, gait_scan=gait_scan
    )
    if revised is rows:
        return result
    return {
        **result,
        "selected": [[a, np.asarray(q).tolist(), rule] for a, q, rule in revised],
    }


def in_flight(record, found):
    """Replay independent grayscale families on the same editable geometry."""
    from .shape_search import insert_families

    if not found:
        return record
    rows = combine(record, "after")
    revised = insert_families(rows, np.asarray(record["size"]), found)
    if revised is rows:
        return record
    return {
        **record,
        "selected": [[p, np.asarray(q).tolist(), t] for p, q, t in revised],
    }


def census(record, found):
    """Insert distant people in the same order as the full image encoder."""
    from . import census_shape

    if not found:
        return record
    rows = combine(record, "after")
    revised = census_shape.insert(rows, np.asarray(record["size"]), found)
    if revised is rows:
        return record
    return {
        **record,
        "selected": [[p, np.asarray(q).tolist(), t] for p, q, t in revised],
    }


def tableware(record, found):
    """Apply the same tableware bindings used in the ordinary encoder."""
    from . import tableware_shape

    if not found:
        return record
    rows = combine(record, "after")
    revised = tableware_shape.insert(rows, np.asarray(record["size"]), found)
    if revised is rows:
        return record
    return {
        **record,
        "selected": [[p, np.asarray(q).tolist(), t] for p, q, t in revised],
    }


def exterior(record, found):
    """Apply the same exterior bindings used in the ordinary encoder."""
    from . import exterior_shape

    if not found:
        return record
    rows = combine(record, "after")
    revised = exterior_shape.insert(rows, np.asarray(record["size"]), found)
    if revised is rows:
        return record
    return {
        **record,
        "selected": [[p, np.asarray(q).tolist(), t] for p, q, t in revised],
    }


def vehicles(record, found):
    """Add cars and measured glass while preserving existing bindings."""
    from . import motorcar_shape

    if not found:
        return record
    rows = combine(record, "after")
    revised = motorcar_shape.insert(rows, np.asarray(record["size"]), found)
    if revised is rows:
        return record
    return {
        **record,
        "selected": [[p, np.asarray(q).tolist(), t] for p, q, t in revised],
    }


def walkers(record, found):
    """Add linked figures while preserving existing bindings."""
    from . import gait_shape

    if not found:
        return record
    rows = combine(record, "after")
    revised = gait_shape.insert(rows, np.asarray(record["size"]), found)
    if revised is rows:
        return record
    return {
        **record,
        "selected": [[p, np.asarray(q).tolist(), t] for p, q, t in revised],
    }


def spans(record, found):
    """Add bedding outlines while preserving existing bindings."""
    from . import span_shape

    if not found:
        return record
    rows = combine(record, "after")
    revised = span_shape.insert(rows, np.asarray(record["size"]), found)
    if revised is rows:
        return record
    return {
        **record,
        "selected": [[p, np.asarray(q).tolist(), t] for p, q, t in revised],
    }


def planes(record, found):
    """Add indoor surfaces while preserving existing bindings."""
    from . import plane_shape

    if not found:
        return record
    rows = combine(record, "after")
    revised = plane_shape.insert(rows, np.asarray(record["size"]), found)
    if revised is rows:
        return record
    return {
        **record,
        "selected": [[p, np.asarray(q).tolist(), t] for p, q, t in revised],
    }


def objects(record, found):
    """Add measured cars and tables while preserving existing bindings."""
    from . import lineup_shape

    if not found:
        return record
    rows = combine(record, "after")
    revised = lineup_shape.insert(rows, np.asarray(record["size"]), found)
    if revised is rows:
        return record
    return {
        **record,
        "selected": [[p, np.asarray(q).tolist(), t] for p, q, t in revised],
    }


def local_people(record, found):
    """Append independently confirmed families without disturbing earlier bindings."""
    from . import near_shape

    if not found:
        return record
    rows = combine(record, "after")
    revised = near_shape.insert(rows, np.asarray(record["size"]), found)
    if revised is rows:
        return record
    return {
        **record,
        "selected": [[p, np.asarray(q).tolist(), t] for p, q, t in revised],
    }


def foreground(record, found):
    """Resolve new outlines against the previously assembled foreground."""
    from . import cluster_shape

    if not found:
        return record
    rows = combine(record, "after")
    revised = cluster_shape.insert(rows, np.asarray(record["size"]), found)
    if revised is rows:
        return record
    return {
        **record,
        "selected": [[p, np.asarray(q).tolist(), t] for p, q, t in revised],
    }


def devices(record, found):
    """Resolve measured screens against the previously assembled foreground."""
    from . import bezel_shape

    if not found:
        return record
    rows = combine(record, "after")
    revised = bezel_shape.insert(rows, np.asarray(record["size"]), found)
    if revised is rows:
        return record
    return {
        **record,
        "selected": [[p, np.asarray(q).tolist(), t] for p, q, t in revised],
    }


def support(record, found):
    """Complete the scene behind the measured foreground after resolving conflicts."""
    from . import terrain_shape

    if found is None:
        return record
    rows = combine(record, "after")
    layers = terrain_shape.insert(rows, np.asarray(record["size"]), found)
    if layers is rows:
        return record
    p, q, t = layers[0]
    return {**record, "selected": [[p, q.tolist(), t], *layers[1:]]}


def contextualize(record, gray, *, peaks=(), fine=None, source=None):
    """Run visual context before scoring. Keep all image data out of the record."""
    from . import (
        contour_heads,
        distant_shape,
        gather_shape,
        hem_shape,
        march_shape,
        outline_shape,
        overlap_shape,
        pedestrian_shape,
        racket_shape,
        signal_shape,
        stride_shape,
    )
    from .group_shape import reconsider
    from .object_shapes import GATHER_RULE, MARCH_RULE, OUTLINE_RULE, PEDESTRIAN_RULE

    rows = combine(record, "after")
    small = list(gather_shape.propose(gray))
    footprints = pedestrian_shape.peaks_for(gray)
    walking = list(pedestrian_shape.propose(gray, footprints))
    upright = list(march_shape.propose(gray, footprints))
    if (
        not small
        and not walking
        and not upright
        and fine is None
        and source is None
        and not peaks
        and not any(p.get("role") == "person_head" for p, _, _ in rows)
    ):
        return record
    items = Pieces(np.asarray(record["size"]) * 4)
    items.rows = [(p, np.asarray(q) * 4, {"rule": t}) for p, q, t in rows]
    report = reconsider(gray, items, peaks=peaks)
    attached, duplicates = contour_heads.attach(gray, items, peaks)
    scan = distant_shape.search(fine) if fine is not None else None
    distant = (
        0
        if scan is None
        else distant_shape.append(items, distant_shape.propose(fine, scan=scan))
    )
    tiny = distant_shape.append(items, small, rule=GATHER_RULE)
    extra = distant_shape.append(items, walking, rule=PEDESTRIAN_RULE)
    profiles = distant_shape.append(
        items, outline_shape.propose(gray, peaks), rule=OUTLINE_RULE
    )
    rackets = (
        racket_shape.supplement(items, racket_shape.finer(source))
        if source is not None
        else 0
    )
    signals = (
        signal_shape.supplement(items, signal_shape.finer(source))
        if source is not None
        else 0
    )
    changed = stride_shape.refine(gray, items, scan, peaks=peaks)
    changed += hem_shape.refine(gray, items)
    changed += distant_shape.append(items, upright, rule=MARCH_RULE)
    changed += len(overlap_shape.resolve(items))
    if not (
        changed
        or signals
        or rackets
        or profiles
        or tiny
        or extra
        or report["rejected"]
        or report["added"]
        or attached
        or duplicates
        or distant
    ):
        return record
    selected = [[p, (q / 4).tolist(), t["rule"]] for p, q, t in items.rows]
    return {**record, "selected": selected}


def combine(record, mode):
    """Preserve order and ownership when a whole experimental family is disabled."""
    if mode == "after" and "selected" in record:
        return record["selected"]
    rows = record["before"].copy()
    if mode == "before":
        return rows
    extras = record["tested"]
    starts = [i for i, (part, _, _) in enumerate(extras) if "parent" not in part]
    for i, stop in pairwise(starts + [len(extras)]):
        family = extras[i:stop]
        role = family[0][0]["role"]
        if mode == "after" and not enabled(role, [r[0]["role"] for r in family[1:]]):
            continue
        if role == "person" and duplicate_person(rows, family[1][1]):
            continue
        if (
            role == "chair"
            and family[0][2] != SPINDLE_RULE
            and duplicate_chair(rows, family[0][1])
        ):
            continue
        root = len(rows)
        if root + len(family) > 96:
            continue
        for j, (part, outline, rule) in enumerate(family):
            if j:
                if not i <= part["parent"] < i + j:
                    raise ValueError("Invalid parent in proposal family")
                part = {**part, "parent": root + part["parent"] - i}
            rows.append([part, outline, rule])
    return layer(rows)


def latent(size, rows, version):
    parts = []
    for part, q, _ in rows:
        # Match frames.outline_encoding, including collisions at tiny scales.
        view = np.rint(np.asarray(size) * 256 / max(size))
        offset = (256 - view) * 0.5
        # Preserve the earlier arithmetic order on half-grid ties.
        outline = encode_outline(
            q, view / size, offset, projected=np.asarray(q) * view / size + offset
        )
        parts.append({**part, "outline": outline})
    return {
        "vocabulary": version,
        "instances": [],
        "structure": {"pieces": parts} if parts else {},
    }


def rate(rows, size, ref, category):
    """One entry per predicted instance. Only one prediction can claim each reference."""
    test = [(part, 4 * np.asarray(q), {"rule": rule}) for part, q, rule in rows]
    obj = measurements(tuple(size[::-1]), test)
    names = {part["role"] for part, _, _ in rows if "role" in part}
    labels = sorted(
        {
            p["role"]
            for j, (p, _, _) in enumerate(rows)
            if "role" in p
            and obj["source"]["measurements"][f"/structure/pieces/{j}"]["spans"]
        }
    )
    scored = []
    for name in sorted(names & category.keys()):
        cid = category[name]
        truths = [
            a["id"]
            for a in ref["categories"]
            if a["category_id"] == cid and not a["iscrowd"]
        ]
        actual = list(reference_masks(ref, tuple(size[::-1]), cid))
        preds = predicted(obj, name)
        indices = [i for i, (part, _, _) in enumerate(rows) if part.get("role") == name]
        assert len(indices) == len(preds) and len(actual) == len(truths)
        matches = [{"piece": i, "role": name} for i in indices]
        box = np.zeros((len(preds), len(actual)))
        mask = np.zeros_like(box)
        for i, (m, _) in enumerate(preds):
            bounds = rectangle(m)
            for j, (ext, truth, _) in enumerate(actual):
                box[i, j] = box_iou(bounds, ext)
                mask[i, j] = (m & truth).sum() / max(1, (m | truth).sum())
        for kind, values in (("box", box), ("mask", mask)):
            for i, j in assignment(values):
                matches[i][kind] = truths[j]
                matches[i][kind + "_iou"] = round(float(values[i, j]), 4)
        scored.extend(matches)
    return {"labels": labels, "detections": scored}


def summarize(rows):
    stats = Counter()
    classes = {}
    for ids, score in rows:
        stats["photos"] += 1
        stats["instances"] += len(ids)
        stats["blank"] += int(not score["labels"])
        for name in ids.values():
            classes.setdefault(name, Counter())["instances"] += 1
        detections = score["detections"]
        stats["photos_with_proposal"] += int(bool(detections))
        stats["predictions"] += len(detections)
        for d in detections:
            counts = classes.setdefault(d["role"], Counter())
            counts["predictions"] += 1
            for key in ("box", "mask"):
                counts[key + "_hits"] += int(key in d)
        for key in ("box", "mask"):
            hits = sum(key in d for d in detections)
            stats[key + "_hits"] += hits
            stats["photos_any_" + key] += int(hits > 0)
            stats["photos_all_" + key] += int(bool(ids) and hits == len(ids))
    stats["classes"] = {k: dict(v) for k, v in sorted(classes.items())}
    return dict(stats)


def evaluate(records, refs, classes, groups, small, out):
    version = json.loads(DEFAULT.read_bytes())["version"]
    category = {label: idx for idx, label in classes.items()}
    results = {}
    out.mkdir(exist_ok=True, parents=True)
    with (
        ZipFile(out / "automatic.zip", "w", ZIP_DEFLATED) as archive,
        (out / "errors.jsonl").open("w") as ledger,
    ):
        for rec in records:
            uid = rec["id"]
            ref = refs[str(uid)]
            ids = {
                o["id"]: classes[o["category_id"]]
                for o in ref["categories"]
                if not o["iscrowd"]
            }
            scores = {}
            for mode in ("before", "after", "all_candidates"):
                rows = combine(rec, mode)
                scores[mode] = (
                    scores["before"]
                    if mode != "before" and not rec["tested"] and "selected" not in rec
                    else rate(rows, rec["size"], ref, category)
                )
                if mode == "after":
                    z = latent(rec["size"], rows, version)
                    archive.writestr(
                        f"{uid}/latent.json", json.dumps(z, separators=(",", ":"))
                    )
                    archive.writestr(
                        f"{uid}/rules.json",
                        json.dumps(
                            {
                                "size": rec["size"],
                                "pieces": [
                                    {"rule": t, "polygon": np.round(q, 3).tolist()}
                                    for _, q, t in rows
                                ],
                            },
                            separators=(",", ":"),
                        ),
                    )
            if uid in results:
                raise ValueError("Duplicate image ID")
            results[uid] = (ids, scores)
            review = {"id": uid, "expected": ids, **scores}
            for kind in ("box", "mask"):
                matched = {d[kind] for d in scores["after"]["detections"] if kind in d}
                review["missed_" + kind] = sorted(ids.keys() - matched)
            ledger.write(json.dumps(review, separators=(",", ":")) + "\n")
        archive.writestr(
            "README.txt",
            "Automatic structure-only estimates from the 160-pixel unpadded images. Each rules.json lists measured polygons in the input frame, in the same order as latent pieces. Labels are tentative. An empty structure means abstention. There are no reference annotations in these files.\n",
        )
    all_ids = {uid for split in groups.values() for uid in split}
    if set(results) != all_ids or sum(map(len, groups.values())) != len(all_ids):
        raise ValueError("Incomplete or overlapping evaluation inventory")
    report = {}
    for name, subset in {
        **groups,
        "original35": sorted(small),
        "all": sorted(all_ids),
    }.items():
        report[name] = {
            mode: summarize([(results[i][0], results[i][1][mode]) for i in subset])
            for mode in ["before", "after", "all_candidates"]
        }
    (out / "scorecard.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", type=int, default=3)
    args = p.parse_args()
    groups, small = inventory()
    tasks = [
        (i, g not in ("development", "reserved"))
        for g, ids in groups.items()
        for i in ids
    ]
    with Pool(args.jobs) as pool:
        records = list(pool.imap(infer, tasks, chunksize=4))
    names = categories(args.archive)
    refs = references(args.archive, {r["id"] for r in records}, categories=names)
    evaluate(records, refs, names, groups, small, args.out)


if __name__ == "__main__":
    main()
