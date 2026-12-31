"""Trace actual programs, then intervene on a named address in each."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image

from assembly.local import FILE, Local
from assembly.part_edit import articulate
from assembly.range_program import decode
from assembly.range_words import unpack
from assembly.render import view
from motion.front import draw
from planning.data import ROOT
from planning.model import Planner
from planning.trace import trace
from transfer_pose.read import Decoder
from tree.evaluate import appearance, project
from tree.probe import select

OUT = ROOT / "dependencies"


def caption(model, name):
    prompt = "a " + name
    grid, p, obs = model.generate(prompt, 0, inspect=True)
    path = trace(model, grid, p, obs, 64, 64)
    choice = path["splits"][0]
    before = choice["choice"]["id"]
    after = choice["alternative"]["id"]
    changed = deepcopy(p)
    changed["splits"]["8"][4][4] = after
    fixed = model.replay(changed)
    diff = np.any(fixed != grid, axis=-1)
    assert not np.any(diff[:16]) and not np.any(diff[20:])
    assert not np.any(diff[:, :16]) and not np.any(diff[:, 20:])
    actual, _, _ = model.generate(prompt, 0, force={(8, 4, 4): after})
    for tag, g in (("before", grid), ("fixed", fixed), ("resampled", actual)):
        model.decode(g).save(OUT / f"{name}_{tag}.png")
    return {
        "prompt": prompt,
        "seed": 0,
        "address": [8, 4, 4],
        "from": before,
        "to": after,
        "direct_cells": int(diff.sum()),
        "resampled_cells": int(np.any(actual != grid, axis=-1).sum()),
        "path": path,
        "entity_nodes": [],
    }


def table():
    data = json.loads(Path("run/assembly_supports.json").read_text())
    code = bytes.fromhex(data["program"]["after"])
    with np.load(FILE) as w:
        xyz, ids = decode(Local(w), code)
    records, _ = unpack(code)
    interventions = []
    for i in [0, 1, 3, 4]:
        new, selected, info = articulate(xyz, ids, i, [0, 0, -32])
        moved = (xyz != new).any(1)
        np.testing.assert_array_equal(moved, selected)
        np.testing.assert_array_equal(selected, ids == i)
        interventions.append(
            {
                "part": i,
                "rotation": [0, 0, -32],
                "moved": int(moved.sum()),
                "unchanged": int((~moved).sum()),
                "command": info["spin"],
            }
        )
        for tag, points in (("before", xyz), ("after", new)):
            Image.fromarray(view(points, 1, selected)[0]).save(
                OUT / f"support{i}_{tag}.png"
            )
    return {
        "program": code.hex(),
        "root": info["root"],
        "parts": records.tolist(),
        "attachments": info["links"],
        "cuts": data["encoding"]["cuts"],
        "interventions": interventions,
    }


def robot():
    m, _ = select("xarm")
    record = next(
        a
        for a in json.loads(Path("run/pose_interventions.json").read_text())["robots"]
        if a["name"] == "xarm"
    )
    assert m["parent"].tolist() == record["parents"]
    decoder = Decoder(m, limit=0)
    enc, f = appearance("xarm", m)
    with np.load("cache/transfer_pose/xarm_eval.npz") as obs:
        camera = project(obs["cameras"][0], f)
    masks = m["masks"]
    owners = [
        "".join(k for k, yes in zip("CAB", row, strict=True) if yes) or "fixed"
        for row in masks[[2, 0, 1]].T
    ]
    groups = {s: np.asarray(owners) == s for s in sorted(set(owners))}
    interventions = []
    for i, case in enumerate(record["cases"][:3]):
        assert case["frame"] == 10 and case["control"] == "ABC"[i]
        pts = [decoder.forward(np.asarray(case[k]) / 255) for k in ["before", "after"]]
        for xyz, tag in zip(pts, ["before", "after"], strict=True):
            rgb = draw(xyz, enc, camera)[0]
            Image.fromarray(rgb).save(OUT / f"arm{i}_{tag}.png")
        moved = np.linalg.norm(pts[0] - pts[1], axis=1) > 1e-8
        np.testing.assert_array_equal(moved, masks[i])
        interventions.append(
            {
                "control": case["control"],
                "before": case["before"],
                "after": case["after"],
                "moved": int(moved.sum()),
                "unchanged": int((~moved).sum()),
                "moved_by_path": {
                    s: int(np.sum(moved & mask)) for s, mask in groups.items()
                },
                "change_iou": {k: v["change"] for k, v in case["scores"].items()},
            }
        )
    return {
        "parent_indices": record["parents"],
        "codes": m["codes"].tolist(),
        "order": ["ABC"[i] for i in decoder.order],
        "sizes": {s: int(mask.sum()) for s, mask in groups.items()},
        "interventions": interventions,
    }


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    m = Planner()
    data = {
        "captions": [caption(m, k) for k in ("giraffe", "table", "robot")],
        "table": table(),
        "xarm": robot(),
    }
    Path("run/plan_concepts.json").write_text(
        json.dumps(data, indent=1, allow_nan=False) + "\n"
    )
    print(
        [
            (r["prompt"], r["from"], r["to"], r["direct_cells"], r["resampled_cells"])
            for r in data["captions"]
        ]
    )
    print(data["xarm"])


if __name__ == "__main__":
    main()
