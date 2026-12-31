"""Replay each program and test one explicitly authored edit per scene."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from tabby.check import blocks, cells, digest, ids
from tabby.large import wide_roundtrip
from tabby.program import edited, render, signal, visibility

from .fit import OUT, SOURCES, reference

EDITS = {
    "jump": ("hand", {"groups/hand/turn_deg": -14}),
    "soup": (
        "garnish",
        {"groups/garnish/shift": [-25, 9], "groups/garnish/turn_deg": -34},
    ),
    "bus": (
        None,
        {
            "surfaces/coachwork/tone/base": [32, 139, 158],
            "surfaces/hatch/tone/base": [36, 140, 163],
        },
    ),
    "boat": ("gull_2", {"groups/gull_2/shift": [47, 16]}),
    "room": ("clock", {"groups/clock/scale": 1.45}),
}


def check(k):
    out = OUT / k
    path = out / "scene.json"
    p = json.loads(path.read_text())
    field = signal(p)
    original = wide_roundtrip(field)
    np.testing.assert_array_equal(original, np.asarray(Image.open(out / "image.png")))
    group, patch = EDITS[k]
    if k == "bus":
        # Repaint ochre details with their panel, retaining dark seals and metal.
        patch = dict(patch)
        for name, o in p["surfaces"].items():
            if not name.startswith(("hatch_", "coachwork_")):
                continue
            red, green, blue = o["tone"]["base"]
            if red - blue > 60 and green > 65:
                patch[f"surfaces/{name}/tone/base"] = [blue, green + 18, red - 18]
    moved = edited(p, patch)
    after = render(moved)
    change = (original != after).any(-1)
    if group:
        support = ids(p, group) | ids(moved, group)
    else:
        touched = [list(p["surfaces"]).index(key.split("/")[1]) + 1 for key in patch]
        support = np.isin(visibility(p), touched)
    outside = ~blocks(cells(support))
    assert change.any() and outside.any() and not change[outside].any()
    Image.fromarray(after).save(out / "edit.png")
    (out / "edit.patch.json").write_text(json.dumps(patch, indent=2) + "\n")
    report = {
        "groups": len(p["groups"]),
        "surfaces": len(p["surfaces"]),
        "bytes": path.stat().st_size,
        "sha256": digest(path),
        "changed_pixels": int(change.sum()),
        "changes_outside_touched_blocks": int(change[outside].sum()),
    }
    if (Path("cache/quality") / (str(SOURCES[k]["image"]) + ".jpg")).exists():
        ref = reference(k, 256).astype("f")
        report.update(
            before_codec_mae=float(np.abs(field - ref).mean()),
            decoded_mae=float(np.abs(original - ref).mean()),
        )
    return report


def run():
    report = {k: check(k) for k in SOURCES}
    text = json.dumps(report, indent=2) + "\n"
    if all("decoded_mae" in row for row in report.values()):
        (OUT / "report.json").write_text(text)
    print(text)


if __name__ == "__main__":
    run()
