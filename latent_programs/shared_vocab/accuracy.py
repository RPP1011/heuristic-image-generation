"""Report one-to-one object recall, precision and failure stages from an audit."""

import argparse
import json
from collections import Counter
from pathlib import Path


def matched_ids(detections, metric):
    """For joint hits the same prediction must match the same target in both audits."""
    if metric == "box_and_mask":
        return {
            str(d["box"])
            for d in detections
            if "box" in d and d["box"] == d.get("mask")
        }
    return {str(d[metric]) for d in detections if metric in d}


def report(folder):
    records = {
        r["id"]: r
        for r in map(json.loads, (folder / "errors.jsonl").read_text().splitlines())
    }
    replay = {
        r["id"]: r["automatic_quantized"]
        for r in map(
            json.loads, (folder / "replay_errors.jsonl").read_text().splitlines()
        )
    }
    if records.keys() != replay.keys():
        raise ValueError("Audit and replay inventories differ")
    counts = Counter(
        d["role"] for r in records.values() for d in r["after"]["detections"]
    )
    offered = set(counts)
    targets = Counter(role for r in records.values() for role in r["expected"].values())
    photos = len(records)
    predicted = counts.total()
    total = targets.total()
    blank = [r for r in records.values() if not r["after"]["labels"]]
    unnamed = Counter(role for r in blank for role in r["expected"].values())
    per_class = {
        role: {
            "instances": targets[role],
            "in_unnamed_photos": unnamed[role],
            "predictions": counts[role],
        }
        for role in sorted(offered | targets.keys())
    }
    summary = {
        "photos": photos,
        "noncrowd_objects": total,
        "proposals": predicted,
        "photos_with_object_proposal": sum(
            bool(r["after"]["detections"]) for r in records.values()
        ),
        "no_visible_name": len(blank),
        "objects_in_unnamed_photos": sum(len(r["expected"]) for r in blank),
        "classes_with_targets": len(targets),
        "classes_with_predictions": len(offered),
        "targets_without_any_class_predictions": sum(
            n for role, n in targets.items() if role not in offered
        ),
    }
    for metric in ("box", "mask", "box_and_mask"):
        measured = set()
        quantized = set()
        reasons = Counter()
        by_role = Counter()
        any_hit = complete = exact = 0
        for uid, r in records.items():
            detected = r["after"]["detections"]
            present = {d["role"] for d in detected}
            tested = {d["role"] for d in r["all_candidates"]["detections"]}
            hits = matched_ids(detected, metric)
            saved = matched_ids(replay[uid], metric)
            if not (hits | saved) <= r["expected"].keys():
                raise ValueError("Invalid match")
            any_hit += bool(hits)
            complete += bool(hits) and len(hits) == len(r["expected"])
            exact += bool(hits) and len(hits) == len(r["expected"]) == len(detected)
            measured.update((uid, i) for i in hits)
            quantized.update((uid, i) for i in saved)
            for idx, role in r["expected"].items():
                if idx in hits:
                    by_role[role] += 1
                    continue
                if role not in offered:
                    reason = "class_absent_across_inventory"
                elif role in present:
                    reason = "wrong_location_or_count"
                elif role in tested:
                    reason = "experimental_only"
                else:
                    reason = "no_same_class_candidate_in_photo"
                reasons[reason] += 1
        for role, data in per_class.items():
            data[metric] = {
                "hits": by_role[role],
                "precision": by_role[role] / counts[role] if counts[role] else None,
                "recall": by_role[role] / targets[role] if targets[role] else None,
            }
        n = len(measured)
        assert n == by_role.total()
        assert n + reasons.total() == total
        summary[metric] = {
            "hits": n,
            "recall": n / max(1, total),
            "precision": n / max(1, predicted),
            "unmatched_predictions": predicted - n,
            "photos_with_any_hit": any_hit,
            "photos_with_all_hits": complete,
            "photos_with_all_hits_and_no_extra_predictions": exact,
            "misses": reasons,
            "integer_replay_hits": len(quantized),
            "lost_on_replay": len(measured - quantized),
            "gained_on_replay": len(quantized - measured),
        }
    summary["by_class"] = per_class
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.folder), indent=2))
