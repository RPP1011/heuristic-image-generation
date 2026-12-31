"""Audit completeness of the official judge's image-level JSONL. Never scores pixels."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from generate import DEFAULT, SEEDS, metadata


def audit(lines, results):
    expected = {
        (f"{i:05d}", "samples", f"{k:04d}.png"): json.loads(line)
        for i, line in enumerate(lines)
        for k in range(len(SEEDS))
    }
    by_tag = defaultdict(list)
    for raw in results:
        row = json.loads(raw)
        key = Path(row["filename"]).parts[-3:]
        if key not in expected:
            raise ValueError(f"Unexpected or duplicate image: {key}")
        item = expected.pop(key)
        if (
            json.loads(row["metadata"]) != item
            or row["prompt"] != item["prompt"]
            or row["tag"] != item["tag"]
            or not isinstance(row["correct"], bool)
        ):
            raise ValueError(f"Invalid judge output at {key}")
        by_tag[row["tag"]].append(row["correct"])
    if expected:
        raise ValueError(f"Missing {len(expected)} judge outputs")
    task_means = {k: mean(scores) for k, scores in by_tag.items()}
    return {
        "count": sum(map(len, by_tag.values())),
        "tasks": task_means,
        "macro": mean(task_means.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument(
        "--out", type=Path, default=DEFAULT, help="Folder used by generate.py"
    )
    args = parser.parse_args()
    with args.results.open() as reader:
        print(json.dumps(audit(metadata(args.out), reader), indent=2))
