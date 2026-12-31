"""Attach all counterfactual results to the offline editable calibrated trees."""

import base64
import json
from pathlib import Path

import numpy as np
from PIL import Image

from tree.viewer import NAMES, export, page

from .read import HELD, ROOT


def picture(name, t, i, j):
    data = {}
    union = np.zeros((128, 128), bool)
    for kind in ["initial", "add", "tree", "truth"]:
        path = ROOT / f"{name}_{t}_{i}_{j}_{kind}.png"
        with Image.open(path) as image:
            union |= (np.asarray(image) != 232).any(2)
        data[kind] = (
            "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()
        )
    y, x = np.where(union)
    side = max(np.ptp(x) + 10, (np.ptp(y) + 10) * 1.65)
    data["crop"] = [
        float(side),
        float(x.max() + x.min() + 1) / 2,
        float(y.max() + y.min() + 1) / 2,
    ]
    return data


def main():
    rows = json.loads(Path("run/pose_interventions.json").read_text())["robots"]
    models = []
    for row in rows:
        name = row["name"]
        if name not in HELD:
            continue
        m = export(name, True)
        assert m["parents"] == row["parents"]
        m.update(id=name, name=NAMES[name], split="Test clip", cases=row["cases"])
        for case in m["cases"]:
            i = ord(case["control"]) - 65
            case["views"] = [picture(name, case["frame"], i, j) for j in range(3)]
        models.append(m)
    shell = page(models)
    panel, script = (
        Path(__file__).with_suffix(".html").read_text().split("<!--script-->")
    )
    shell = shell.replace("<!--study-panel-->", panel).replace(
        "</body>", script + "</body>"
    )
    (ROOT / "viewer.html").write_text(shell)


if __name__ == "__main__":
    main()
