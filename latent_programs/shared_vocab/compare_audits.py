"""Compare two structural audits by reference identity, including regressions."""

import argparse
import json
from collections import Counter
from pathlib import Path


def ledger(path):
    rows = {}
    with (path / "errors.jsonl").open() as stream:
        for line in stream:
            entry = json.loads(line)
            if entry["id"] in rows:
                raise ValueError("duplicate photo")
            rows[entry["id"]] = entry
    return rows


def matched(rows, measure):
    return {
        (photo, int(ref))
        for photo, row in rows.items()
        for ref in row["expected"]
        if int(ref) not in row["missed_" + measure]
    }


def compare(previous, current):
    old, new = map(ledger, (previous, current))
    if old.keys() != new.keys() or any(
        row["expected"] != new[i]["expected"] for i, row in old.items()
    ):
        raise ValueError("audits must contain identical photos and targets")
    result = {"splits": {}, "changes": {}, "classes": {}}
    for name, path in (("previous", previous), ("current", current)):
        scores = json.loads((path / "scorecard.json").read_text())
        for split, modes in scores.items():
            result["splits"].setdefault(split, {})[name] = {
                k: v for k, v in modes["after"].items() if isinstance(v, int)
            }
        result["classes"][name] = {
            k: v
            for k, v in scores["all"]["after"]["classes"].items()
            if v.get("predictions")
        }
        parts = json.loads((path / "parts.json").read_text())
        result.setdefault("parts", {})[name] = Counter(
            p["status"] for notes in parts.values() for p in notes
        )
    for measure in ("box", "mask"):
        before, after = (matched(rows, measure) for rows in (old, new))
        totals = result["splits"]["all"]
        if (len(before), len(after)) != tuple(
            totals[k][measure + "_hits"] for k in ("previous", "current")
        ):
            raise ValueError("scorecard and ledger disagree")
        result["changes"][measure] = {
            "gained": sorted(after - before),
            "lost": sorted(before - after),
        }
    before, after = (
        {i for i, row in rows.items() if row["after"]["labels"]} for rows in (old, new)
    )
    result["changes"]["photos_with_names"] = {
        "gained": sorted(after - before),
        "lost": sorted(before - after),
    }
    result["crowds"] = json.loads((current / "crowds.json").read_text())["summary"]
    result["replay"] = json.loads((current / "replay.json").read_text())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("previous", "current", "destination"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    result = compare(args.previous, args.current)
    args.destination.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
