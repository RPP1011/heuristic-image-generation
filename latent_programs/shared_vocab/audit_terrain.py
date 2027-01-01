"""Score coarse background extent and semantic specificity separately."""

import argparse
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from .replay_labels import project
from .review_parts import mask
from .terrain_shape import HERE


def audit(folder, subset):
    notes = json.loads((HERE / f"terrain_{subset}.json").read_bytes())
    totals = Counter()
    photos = {}
    with ZipFile(folder / "automatic.zip") as archive:
        for uid, mark in notes.items():
            z = json.loads(archive.read(uid + "/latent.json"))
            info = json.loads(archive.read(uid + "/rules.json"))
            size = w, h = info["size"]
            observed = project(z, size)
            pieces = [
                (i, p["role"], q)
                for i, (p, q, _) in enumerate(observed)
                if p.get("role") in ("road", "ground")
            ]
            positive = mark[0] in "gr"
            totals["photos"] += 1
            totals["marked"] += positive
            totals["roads_marked"] += mark[0] == "r"
            r = photos[uid] = {"mark": mark}
            if not pieces:
                continue
            [(i, role, poly)] = pieces
            totals["proposed"] += 1
            totals["roads_proposed"] += role == "road"
            r["role"] = role
            if not positive:
                totals["wrong_presence"] += 1
                continue
            wanted = "ground" if mark[0] == "g" else "road"
            y = h * int(mark[1]) / 10
            actual = mask(size, [0, y, w, y, w, h, 0, h])
            totals["right_presence"] += 1
            totals["right_role"] += role == wanted
            for key, v in [("iou", info["pieces"][i]["polygon"]), ("replay_iou", poly)]:
                predicted = mask(size, v)
                iou = float(
                    (actual & predicted).sum() / max(1, (actual | predicted).sum())
                )
                r[key] = round(iou, 5)
                totals[key + "_half"] += iou >= 0.5
                totals[key + "_and_role"] += iou >= 0.5 and wanted == role
                totals[key + "_and_road"] += iou >= 0.5 and wanted == role == "road"
    return dict(totals), photos


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    folder = cli.parse_args().folder
    data = {"totals": {}, "photos": {}}
    for name in ("marks", "review", "check"):
        counters, photos = audit(folder, name)
        print(name, counters)
        data["totals"][name] = counters
        data["photos"][name] = photos
    (folder / "terrain.json").write_text(json.dumps(data, indent=2) + "\n")
