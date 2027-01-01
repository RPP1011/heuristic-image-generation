"""Check a translated panel against the same edit with child bindings removed."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import numpy as np

from tabby.program import signal

from .library import Library
from .room_study import sample


def compare(lib, z, index):
    env = z["environment"]["regions"]
    x, y, r, b = env[index]["box"]
    pad = env[index]["rim"][0]
    # Keep the destination in view, avoiding the other inferred panels.
    neighbors = [t["box"] for i, t in enumerate(env) if i != index and "rim" in t]
    shifts = [(d, 0) for d in (36, -36, 24, -24)] + [(0, d) for d in (36, -36, 24, -24)]
    for dx, dy in shifts:
        if min(x + dx, y + dy, 256 - r - dx, 256 - b - dy) < pad + 1:
            continue
        if any(
            x + dx < right + 10
            and r + dx > left - 10
            and y + dy < bottom + 10
            and b + dy > top - 10
            for left, top, right, bottom in neighbors
        ):
            continue
        break
    else:
        return None

    before = signal(lib.expand(z))
    moved = deepcopy(z)
    regions = moved["environment"]["regions"]
    regions[index]["shift"] = [dx, dy]
    after = signal(lib.expand(moved))
    children = 0
    for region in regions:
        if region.get("parent") == index:
            children += 1
            del region["parent"]
    unbound = signal(lib.expand(moved))
    ys, xs = np.mgrid[:256, :256]
    area = (xs > x) & (xs < r - 1) & (ys > y) & (ys < b - 1)
    clear = np.ones((256, 256), bool)
    for u, v in [(0, 0), (dx, dy)]:
        clear &= ~(
            (xs >= x + u - pad - 2)
            & (xs <= r + u + pad + 2)
            & (ys >= y + v - pad - 2)
            & (ys <= b + v + pad + 2)
        )

    def difference(arr):
        return round(
            float(
                np.mean(np.abs(before[area] - np.roll(arr, (-dy, -dx), (0, 1))[area]))
            ),
            4,
        )

    return {
        "panel": index,
        "shift": [dx, dy],
        "children": children,
        "bound": difference(after),
        "unbound": difference(unbound),
        "outside_max": round(float(abs(before - after)[clear].max()), 4),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    folder = cli.parse_args().folder
    lib = Library()
    rows = []
    for group, ids in zip(("indoor", "other"), sample(), strict=True):
        for uid in ids:
            z = json.loads((folder / str(uid) / "latent.json").read_bytes())
            for j, region in enumerate(z.get("environment", {}).get("regions", [])):
                if "rim" not in region:
                    continue
                result = compare(lib, z, j)
                if result:
                    rows.append({"uid": uid, "group": group, **result})
    (folder / "panel-edits.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(
        len(rows),
        sum(x["children"] > 0 for x in rows),
        {k: np.mean([r[k] for r in rows]) for k in ("bound", "unbound", "outside_max")},
    )
