"""Score automatic room outlines on the separate 700-photo surface review."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .plane_shape import HERE, ROLES
from .replay_labels import project
from .review_parts import mask
from .structural_study import assignment


def region(size, coords):
    if len(coords) == 4:
        x, y, r, b = coords
        coords = [x, y, r, y, r, b, x, b]
    return mask(size, np.asarray(coords).reshape(-1, 2) * np.asarray(size) / 10)


def strip(m):
    """Keep the vertical centroid and area. Drop all lateral shape information."""
    h, w = m.shape
    rows = round(m.sum() / w)
    out = np.zeros_like(m)
    if rows:
        y = int(np.clip(round(np.where(m)[0].mean() - (rows - 1) / 2), 0, h - rows))
        out[y : y + rows] = True
    return out


def score(pred, targets):
    iou = np.zeros((len(pred), len(targets)))
    for i, a in enumerate(pred):
        for j, b in enumerate(targets):
            iou[i, j] = (a & b).sum() / max(1, (a | b).sum())
    pairs = assignment(iou)
    return {
        "predicted": len(pred),
        "marked": len(targets),
        "matched": len(pairs),
        "paired_iou": [round(float(iou[a, b]), 5) for a, b in pairs],
        "best_iou": [round(float(v), 5) for v in iou.max(axis=1, initial=0)],
    }


def read(z, uid):
    scene = json.loads(z.read(f"{uid}/latent.json"))
    trace = json.loads(z.read(f"{uid}/rules.json"))
    size = trace["size"]

    def footprints(rows):
        rows = list(rows)
        return {
            role: [mask(size, q) for part, q, _ in rows if part.get("role") == role]
            for role in ROLES
        }

    measured = footprints(
        (part, piece["polygon"], None)
        for part, piece in zip(
            scene["structure"].get("pieces", []), trace["pieces"], strict=True
        )
    )
    rounded = footprints(project(scene, size))
    return size, measured, rounded


def totals(detail):
    results = {}
    for name in ("prior", "current", "integer", "additional", "additional_strips"):
        results[name] = {}
        for key in (*ROLES, "overall"):
            rows = [
                scores[name]
                for records in detail.values()
                for role, scores in records.items()
                if key in (role, "overall")
            ]
            data = {
                k: sum(row[k] for row in rows)
                for k in ("predicted", "marked", "matched")
            }
            data["unmatched_predictions"] = data["predicted"] - data["matched"]
            data["unmatched_marks"] = data["marked"] - data["matched"]
            results[name][key] = data
    return results


def audit(previous, current):
    notes = json.loads((HERE / "plane_review.json").read_bytes())
    fitting = json.loads((HERE / "plane_marks.json").read_bytes())
    if len(notes) != 700 or notes.keys() & fitting.keys():
        raise ValueError("unexpected review set")
    details = {}
    with ZipFile(previous) as before, ZipFile(current) as after:
        for uid, marks in notes.items():
            size, old, _ = read(before, uid)
            view, full, quantized = read(after, uid)
            if view != size:
                raise ValueError(uid)
            results = {}
            for role in ROLES:
                targets = [region(size, coords) for k, *coords in marks if k == role[0]]
                if old[role]:
                    np.testing.assert_array_equal(old[role], full[role])
                new = full[role][len(old[role]) :]
                results[role] = {
                    "prior": score(old[role], targets),
                    "current": score(full[role], targets),
                    "integer": score(quantized[role], targets),
                    "additional": score(new, targets),
                    "additional_strips": score([strip(m) for m in new], targets),
                }
            details[uid] = results
    return {
        "photos": len(notes),
        "photos_with_marks": sum(bool(v) for v in notes.values()),
        "totals": totals(details),
        "details": details,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("previous", type=Path)
    cli.add_argument("current", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    report = audit(args.previous, args.current)
    args.output.write_text(json.dumps(report, separators=(",", ":")) + "\n")
    for name, results in report["totals"].items():
        print(
            name,
            [
                (role, *(data[k] for k in ("predicted", "matched", "marked")))
                for role, data in results.items()
            ],
        )
