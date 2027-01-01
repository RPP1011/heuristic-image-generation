"""Audit coarse water surfaces independently of the objects that occlude them."""

import argparse
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .audit_sky import mask, overlap
from .measure_ripple import target
from .replay_labels import project
from .ripple_shape import HERE


def measure(archive, sample):
    fit = json.loads((HERE / "ripple_fit.json").read_bytes())
    fit.update(json.loads((HERE / "swell_marks.json").read_bytes()))
    marks = json.loads((HERE / f"ripple_{sample}.json").read_bytes())
    totals = {}
    rows = {}
    with ZipFile(archive) as z:
        for uid, mark in marks.items():
            scene = json.loads(z.read(f"{uid}/latent.json"))
            trace = json.loads(z.read(f"{uid}/rules.json"))
            w, h = trace["size"]
            true = target(mark)[np.floor(10 * (np.arange(h) + 0.5) / h).astype(int)]
            true = np.broadcast_to(true, (h, w))
            projected = project(scene, (w, h))
            hits = [
                (trace["pieces"][j]["polygon"], q)
                for j, (p, q, _) in enumerate(projected)
                if p.get("role") == "water"
            ]
            stats = {
                "marked": bool(true.any()),
                "outside_fit": uid not in fit,
                "proposed": bool(hits),
            }
            if hits:
                [(raw, replay)] = hits
                for k, p in [("iou", raw), ("integer_iou", replay)]:
                    stats[k] = round(float(overlap(mask((h, w), p), true)), 5)
            rows[uid] = stats
            for key in ("all", "outside_fit" if uid not in fit else "inside_fit"):
                ctr = totals.setdefault(key, Counter())
                ctr["photos"] += 1
                ctr["marked"] += stats["marked"]
                ctr["proposed"] += stats["proposed"]
                ctr["water_present"] += stats["proposed"] and stats["marked"]
                ctr["matches"] += stats.get("iou", 0) >= 0.5
                ctr["integer_matches"] += stats.get("integer_iou", 0) >= 0.5
    return {"totals": totals, "photos": rows}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    result = {
        k: measure(args.folder / "automatic.zip", k)
        for k in ("fit", "check", "review", "swell")
    }
    for k, r in result.items():
        print(k, r["totals"])
    (args.folder / "water.json").write_text(json.dumps(result, indent=2) + "\n")
