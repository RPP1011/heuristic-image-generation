"""Build the offline still generator. Only point codes and transforms enter the page."""

import base64
import json
from pathlib import Path

import numpy as np

from joints.data import DEV, FRESH
from tree.evaluate import appearance
from tree.fit import DEV as ROBOT_DEV
from tree.fit import HELD
from tree.probe import select
from tree.viewer import NAMES, _command, _order

from .eval import ROOT, scene

LABELS = (
    "Laptop",
    "Drawer",
    "USB drive",
    "Utility knife",
    "Folding chair",
    "Refrigerator",
    "Oven",
    "Scissors",
    "Stapler",
    "Washer",
)


def subject(name):
    if name in DEV + FRESH:
        points, enc, active, code = scene(name)
        m = {"codes": code[None], "masks": active[None], "parent": np.array([-1])}
        label = LABELS[(DEV + FRESH).index(name)]
    else:
        m, _ = select(name)
        points = m["points"][:, :3].astype(float)
        enc, _ = appearance(name, m)
        label = NAMES[name]
    origin, radius, cameras, tags = enc
    # Keep high precision before posing, then round to 8-bit coordinates at projection.
    rec = np.empty((len(points), 10), np.uint8)
    coords = np.rint((points - origin) * (32767 / radius)).astype("<i2")
    rec[:, :6] = coords.view("u1").reshape(-1, 6)
    rec[:, 6:9] = tags
    rec[:, 9] = np.packbits(m["masks"].astype(bool), axis=0, bitorder="little")[0]
    return {
        "id": name,
        "name": label,
        "household": name in DEV + FRESH,
        "origin": origin.tolist(),
        "radius": float(radius),
        "cameras": [c.center.tolist() for c in cameras],
        "commands": [_command(c) for c in m["codes"]],
        "parent": m["parent"].tolist(),
        "order": _order(m["parent"].tolist()),
        "cloud": base64.b64encode(rec.tobytes()).decode(),
    }


def main():
    models = [subject(name) for name in DEV + FRESH + ROBOT_DEV + HELD]
    data = json.dumps(models, separators=(",", ":"), allow_nan=False)
    page = Path(__file__).with_suffix(".html").read_text()
    ROOT.mkdir(exist_ok=True, parents=True)
    (ROOT / "studio.html").write_text(page.replace("/*data*/[]", data))
    print(len(models), len(data))


if __name__ == "__main__":
    main()
