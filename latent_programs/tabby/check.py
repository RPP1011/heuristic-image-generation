"""Verify the saved scene against the decoder, controlled edits and the published view."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from confluence.code import decode

from .fit import OUT
from .program import S, compile_scene, edited, render, visibility


def read():
    return json.loads((OUT / "scene.json").read_text())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def ids(p, parent):
    owners = []
    for i, item in enumerate(p["surfaces"].values(), 1):
        g = item["parent"]
        while g:
            if g == parent:
                owners.append(i)
                break
            g = p["groups"][g].get("parent")
    return np.isin(visibility(p), owners)


def cells(a, all_sites=False):
    a = a.reshape(64, 4 * S, 64, 4 * S)
    return a.all((1, 3)) if all_sites else a.any((1, 3))


def blocks(a):
    return a.repeat(4, 0).repeat(4, 1)


def run():
    p = read()
    z = compile_scene(p)
    assert set(z) == {"tokens"} and np.array(z["tokens"]).shape == (64, 64, 5)
    original = decode(z)
    np.testing.assert_array_equal(original, np.asarray(Image.open(OUT / "tabby.png")))
    # Reordering the scene description must not alter occlusion.
    rev = {**p, "surfaces": dict(reversed(p["surfaces"].items()))}
    assert compile_scene(rev) == z
    controls = {
        "head": {"groups/head/turn_deg": 8, "groups/head/shift": [1, -4]},
        "body": {"groups/cat/shift": [-8, 4]},
        "tail": {
            "surfaces/striped_tail/tone/" + k: [0, 0, 0]
            for k in p["surfaces"]["striped_tail"]["tone"]
            if k.startswith(("ring", "sheen"))
        },
    }
    report = {
        "groups": len(p["groups"]),
        "surfaces": len(p["surfaces"]),
        "markings": sum(len(o.get("marks", {})) for o in p["surfaces"].values()),
        "edits": {},
    }

    def show(name, image):
        Image.fromarray(image).save(OUT / (name + ".png"))

    show("no_marks", render(p, marks=False, texture=False))
    show("no_grain", render(p, texture=False))
    for name, patch in controls.items():
        moved = edited(p, patch)
        after = render(moved)
        change = (after != original).any(2)
        assert change.any()
        row = {"pixels_changed": int(change.sum())}
        if name == "tail":
            active = blocks(cells(ids(p, "tail")))
            assert not change[~active].any()
            row["changes_outside_tail_blocks"] = int(change[~active].sum())
        if name == "head":
            sibling = blocks(cells(ids(p, "tail"), True))
            assert sibling.any() and not change[sibling].any()
            row["unchanged_tail_pixels_in_full_cells"] = int(sibling.sum())
            for part in ("left_eye", "right_eye", "left_ear", "right_ear", "muzzle"):
                region = blocks(cells(ids(p, part) | ids(moved, part)))
                assert change[region].any()
            assert not change[:100].any()
        if name == "body":
            full = cells(ids(p, "cat"), True)
            compare = blocks(
                np.roll(full, (1, -2), (0, 1)) & cells(ids(moved, "cat"), True)
            )
            expected = np.roll(original, (4, -8), (0, 1))
            assert compare.any()
            row["translated_interior_pixels"] = int(compare.sum())
            row["nonmatching_interior_pixels"] = int(
                np.any(after != expected, axis=2)[compare].sum()
            )
            assert row["nonmatching_interior_pixels"] == 0
            exterior = ~blocks(cells(ids(p, "cat") | ids(moved, "cat")))
            assert change[exterior].any()
            row["lighting_changes_beyond_both_footprints"] = int(change[exterior].sum())
        report["edits"][name] = row
        show(name, after)
        (OUT / (name + ".patch.json")).write_text(json.dumps(patch, indent=2) + "\n")
    report["digest"] = {
        str(a): digest(a)
        for a in (
            Path("codec.py"),
            Path("confluence/code.py"),
            Path("run/book.npy"),
            OUT / "scene.json",
            OUT / "tabby.png",
        )
    }
    print(report["edits"])
    ref = Path("run/one_to_one/reference.png")
    if ref.exists():
        target = np.asarray(Image.open(ref)).astype(float)
        scores = {}
        for k in ["no_marks", "no_grain", "tabby"]:
            a = np.asarray(Image.open(OUT / (k + ".png")))
            err = a - target
            scores[k] = {
                "mae": float(abs(err).mean()),
                "psnr_db": float(10 * np.log10(255**2 / (err**2).mean())),
            }
        report["same_view"] = scores
        print(scores)
    (OUT / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run()
