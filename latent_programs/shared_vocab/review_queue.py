"""Rank unresolved images and distinguish failure stages using evaluation data only."""

import argparse
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from .label_targets import inventory


def failures(record, replay, notes, crowds, original):
    expected = record["expected"]
    after = record["after"]
    detected = {d["role"] for d in after["detections"]}
    tested = {d["role"] for d in record["all_candidates"]["detections"]}
    problems = {}
    for metric in ("box", "mask"):
        for idx in record["missed_" + metric]:
            role = expected[str(idx)]
            stage = (
                "localization_or_count"
                if role in detected
                else ("experimental_only" if role in tested else "no_proposal")
            )
            problems.setdefault(idx, {"role": role, "stage": stage, "missed": []})[
                "missed"
            ].append(metric)
    quantized = replay["automatic_quantized"]
    for metric in ("box", "mask"):
        matched = {d[metric] for d in quantized if metric in d}
        for d in after["detections"]:
            if metric in d and d[metric] not in matched:
                idx = d[metric]
                problems.setdefault(
                    idx, {"role": d["role"], "stage": "rounding", "missed": []}
                )["missed"].append("quantized_" + metric)
    unverified = [
        d["piece"] for d in after["detections"] if "box" not in d or "mask" not in d
    ]
    return {
        "id": record["id"],
        "original35": original,
        "blank": not after["labels"],
        "instances": len(expected),
        "unresolved": problems,
        "unverified_pieces": unverified,
        "crowds": crowds,
        "review_pending": [n["note"] for n in notes if n["status"] != "matched"],
        "additional_review": "partial" if notes else "absent",
        "corrected_failures": [r["id"] for r in replay["corrected_failures"]],
    }


def priority(item):
    # Empty photos first. For a tie use the original review set, then the
    # fraction missed, number of unresolved instances and a stable ID.
    n = len(item["unresolved"])
    return (
        not item["blank"],
        not item["original35"],
        -n / max(1, item["instances"]),
        -n,
        item["id"],
    )


def queue(out, small):
    with (out / "replay_errors.jsonl").open() as stream:
        replay = {r["id"]: r for r in map(json.loads, stream)}
    notes = json.loads((out / "parts.json").read_bytes())
    tasks = []
    with (
        ZipFile(out / "references.zip") as refs,
        (out / "errors.jsonl").open() as stream,
    ):
        for r in map(json.loads, stream):
            uid = r["id"]
            links = json.loads(refs.read(f"{uid}/origins.json"))["links"]
            crowds = [a["id"] for a in links if a.get("shape") == "crowd_extent"]
            tasks.append(
                failures(
                    r, replay.pop(uid), notes.get(str(uid), []), crowds, uid in small
                )
            )
    if replay:
        raise ValueError("Incomplete audit")
    stages = Counter()
    with (out / "queue.jsonl").open("w") as stream:
        for item in sorted(tasks, key=priority):
            stages.update(v["stage"] for v in item["unresolved"].values())
            stream.write(json.dumps(item, separators=(",", ":")) + "\n")
    return stages


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    print(queue(args.out, inventory()[1]))
