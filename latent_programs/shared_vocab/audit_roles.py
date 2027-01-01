"""Count actual label emissions and their recorded visual rules in an automatic audit."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from .accuracy import matched_ids


def report(folder):
    """Trace named pieces, including repeated instances and structurally attached parts.

    A rule description can cover several labels and several searches can share a
    description. It is evidence of an emission path, not a unique detector ID.
    """
    with (folder / "errors.jsonl").open() as f:
        records = list(map(json.loads, f))
    categories = {label for r in records for label in r["expected"].values()}
    counts, attached, photos, predicted, joint = (Counter() for _ in range(5))
    traces, parents, outputs = (defaultdict(Counter) for _ in range(3))
    seen = set()
    with ZipFile(folder / "automatic.zip") as archive:
        for row in records:
            uid = str(row["id"])
            if uid in seen:
                raise ValueError(f"Repeated audit record {uid}")
            seen.add(uid)
            scene = json.loads(archive.read(f"{uid}/latent.json"))
            pieces = scene["structure"].get("pieces", [])
            rules = json.loads(archive.read(f"{uid}/rules.json"))["pieces"]
            for piece, detail in zip(pieces, rules, strict=True):
                name = piece.get("role")
                if not name:
                    continue
                counts[name] += 1
                if "parent" in piece:
                    attached[name] += 1
                    parent = pieces[piece["parent"]].get("role", "(unnamed)")
                    parents[name][parent] += 1
                rule = detail["rule"]
                traces[name][rule] += 1
                outputs[rule][name] += 1
            audit = row["after"]
            photos.update(set(audit["labels"]))
            predicted.update(d["role"] for d in audit["detections"])
            for key in matched_ids(audit["detections"], "box_and_mask"):
                joint[row["expected"][key]] += 1
    roles = []
    for name in sorted(counts.keys() | categories):
        if not counts[name]:
            kind = "unobserved"
        elif not attached[name]:
            kind = "root"
        elif attached[name] == counts[name]:
            kind = "child"
        else:
            kind = "both"
        roles.append(
            {
                "role": name,
                "position": kind,
                "pieces": counts[name],
                "attached": attached[name],
                "visible_photos": photos[name],
                "benchmark_class": int(name in categories),
                "predictions": predicted[name],
                "joint_hits": joint[name],
                "parents": json.dumps(parents[name], sort_keys=True),
                "rules": json.dumps(traces[name], sort_keys=True),
            }
        )
    summary = {
        "photos": len(records),
        "photos_with_labels": sum(bool(r["after"]["labels"]) for r in records),
        "pieces": counts.total(),
        "attached": attached.total(),
        "roles": len(counts),
        "positions": dict(Counter(r["position"] for r in roles if r["pieces"])),
        "categories": len(categories),
        "predicted_classes": len(predicted),
        "matched_classes": len(joint),
        "rule_descriptions": len(outputs),
        "multi_label_descriptions": sum(len(labels) > 1 for labels in outputs.values()),
        "labels_with_multiple_descriptions": sum(len(v) > 1 for v in traces.values()),
    }
    return summary, roles, outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    summary, roles, outputs = report(folder)
    with (folder / "roles.csv").open("w", newline="") as f:
        table = csv.DictWriter(f, fieldnames=list(roles[0]))
        table.writeheader()
        table.writerows(roles)
    with (folder / "rules.csv").open("w", newline="") as f:
        table = csv.writer(f)
        table.writerow(["rule", "distinct_roles", "pieces", "outputs"])
        for rule, labels in sorted(outputs.items()):
            table.writerow(
                [rule, len(labels), labels.total(), json.dumps(labels, sort_keys=True)]
            )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
