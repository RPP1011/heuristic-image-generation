"""Test replay and isolate the changes caused by each zebra edit."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from codec import encode
from confluence.code import book, decode
from tabby.check import blocks, cells, digest, ids
from tabby.program import S, compile_scene, edited, render, signal, visibility

from .fit import OUT, SOURCE, reference

BAND = "barrel_band_04"
EDITS = {
    "raise": (
        "neck",
        {"groups/neck/turn_deg": 10},
        ["mane", "eye", "muzzle", "near_ear", "far_ear"],
    ),
    "leg": (
        "near_hind_lower",
        {"groups/near_hind_lower/turn_deg": -12},
        ["near_hind_hoof"],
    ),
    "hide": (None, {f"surfaces/{BAND}/depth": 0}, []),
}


def read(name):
    return json.loads((OUT / (name + ".json")).read_text())


def replay(p, name):
    z = compile_scene(p)
    assert set(z) == {"tokens"} and np.array(z["tokens"]).shape == (64, 64, 5)
    image = decode(z)
    np.testing.assert_array_equal(image, np.asarray(Image.open(OUT / (name + ".png"))))
    return image


def check_edits(p, original):
    report = {}
    for name, (part, patch, children) in EDITS.items():
        moved = edited(p, patch)
        image = render(moved)
        change = (image != original).any(2)
        if part:
            support = ids(p, part) | ids(moved, part)
        else:
            support = visibility(p) == 1 + list(p["surfaces"]).index(BAND)
        # The unchanged decoder can alter any pixel in a touched 4x4 cell.
        outside = ~blocks(cells(support))
        assert change.any() and outside.any() and not change[outside].any()
        for child in children:
            before = ids(p, child)
            after = ids(moved, child)
            assert before.any() and after.any() and not np.array_equal(before, after)
            assert change[blocks(cells(before | after))].any()
        report[name] = {
            "patch": patch,
            "changed_pixels": int(change.sum()),
            "changed_outside_affected_cells": int(change[outside].sum()),
            "checked_descendants": children,
        }
        (OUT / f"{name}.patch.json").write_text(json.dumps(patch, indent=2) + "\n")
        Image.fromarray(image).save(OUT / f"{name}.png")
    return report


def assess(source, soft, p, first, original):
    target = reference(source, 256).astype("f")
    # Evaluate both on the same hand-supplied, unstriped footprint.
    mask = ids(soft, "zebra").reshape(256, S, 256, S).mean((1, 3)) > 0.5
    direct = decode({"tokens": encode(target[None], book())[0]})

    def scores(image):
        err = abs(image.astype("f") - target)
        return {
            "full_mae": float(err.mean()),
            "animal_mae": float(err[mask].mean()),
            "field_mae": float(err[~mask].mean()),
        }

    return {
        "animal_pixels": int(mask.sum()),
        "soft": scores(first),
        "outlined_before_codec": scores(signal(p)),
        "outlined": scores(original),
        "photo_through_codec_only": scores(direct),
    }


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=SOURCE)
    source = parser.parse_args().source
    p, soft = read("scene"), read("soft")
    assert p["groups"] == soft["groups"]
    assert all(
        p["surfaces"][k]["outline"] == v["outline"] for k, v in soft["surfaces"].items()
    )
    assert all("tone" in v for v in p["surfaces"].values())
    original = replay(p, "zebra")
    first = replay(soft, "soft")
    rev = {**p, "surfaces": dict(reversed(p["surfaces"].items()))}
    np.testing.assert_array_equal(render(rev), original)
    report = {
        "groups": len(p["groups"]),
        "base_surfaces": len(soft["surfaces"]),
        "coat_regions": sum("_band_" in k for k in p["surfaces"]),
        "state_bytes": {
            n: (OUT / f"{n}.json").stat().st_size for n in ("soft", "scene")
        },
        "edits": check_edits(p, original),
        "sha256": {
            str(k): digest(k)
            for k in (
                Path("tabby/program.py"),
                Path("sill/program.py"),
                Path("codec.py"),
                Path("confluence/code.py"),
                Path("run/book.npy"),
                OUT / "scene.json",
                OUT / "zebra.png",
            )
        },
    }
    if source.exists():
        report["same_view"] = assess(source, soft, p, first, original)
        (OUT / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
