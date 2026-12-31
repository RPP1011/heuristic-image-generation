"""Test downstream accuracy and parent versus child edits after decoding."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image

from .fit import BOTTOM, FAR, HOLD, NAMES, TOP, TRAIN, fit
from .program import coordinates, render

OUT = Path("run/sill")


def evaluation(target, pred, axis, cols):
    y, x = np.indices((256, len(cols)))
    x = cols[x]
    d = coordinates(axis, x + 0.5, y + 0.5)[1]
    in_band = (d >= -15) & (d <= 6)
    mae = np.abs(target[:, cols].astype(float) - pred[:, cols])[in_band].mean()

    def locate(pic):
        l = pic[:, cols] @ np.array([0.299, 0.587, 0.114])
        grad = -np.diff(l, axis=0)
        where = np.abs(d[:-1] + 0.5) <= 4
        return np.where(where, grad, -np.inf).argmax(0) + 1

    err = np.abs(locate(target) - locate(pred))
    return {
        "rgb_mae": float(mae),
        "edge_mae_px": float(err.mean()),
        "edge_within_1_px": float((err <= 1).mean()),
    }


def edits(program):
    a = deepcopy(program)
    a["axis"]["center_px"][1] += 8
    y = render(program)
    moved = render(a)
    assert np.array_equal(y[:-8], moved[8:])
    b = deepcopy(program)
    sec = b["section"]
    for row in sec:
        if row["name"] in ["lit_top", "lip"]:
            row["rgb"] = [i - 55 for i in row["rgb"]]
    child = render(b)
    change = (child != y).any(2)
    j, i = np.indices((256, 256))
    _, d = coordinates(program["axis"], i + 0.5, j + 0.5)
    affected = (d > sec[1]["offset_px"]) & (d < sec[4]["offset_px"])
    coverage = affected.reshape(64, 4, 64, 4).any((1, 3)).repeat(4, 0).repeat(4, 1)
    assert change.any() and not np.any(change & ~coverage)
    return (
        {
            "parent_move": {"dy": 8, "mismatched_pixels": 0},
            "child_edit": {
                "delta_rgb": -55,
                "changed_pixels": int(change.sum()),
                "outside_cells": int((change & ~coverage).sum()),
                "in_cells_outside_band": int((change & ~affected).sum()),
            },
        },
        a,
        b,
    )


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    target = np.asarray(Image.open("run/one_to_one/reference.png"))
    programs = fit(target[TOP:BOTTOM, TRAIN])
    axis = programs["tilted"]["axis"]
    summary = {}
    for name, p in programs.items():
        image = render(p)
        summary[name] = {
            k: evaluation(target, image, axis, cols)
            for k, cols in [("fit", TRAIN), ("gap", HOLD), ("extension", FAR)]
        }
        for k, v in summary[name].items():
            print(name, k, round(v["rgb_mae"], 2), round(v["edge_mae_px"], 2))
    original = np.asarray(Image.open("run/one_to_one/state.png"))
    summary["inverse"] = {
        k: evaluation(target, original, axis, cols)
        for k, cols in [("fit", TRAIN), ("gap", HOLD), ("extension", FAR)]
    }
    last = NAMES[0]
    for name in NAMES[1:]:
        now = summary[name]["gap"]
        before = summary[last]["gap"]
        passed = (
            now["rgb_mae"] < before["rgb_mae"]
            and now["edge_mae_px"] <= before["edge_mae_px"] + 0.5
        )
        summary[name]["passed"] = passed
        if passed:
            last = name
    summary["accepted"] = last
    summary["edits"], programs["moved"], programs["dimmed"] = edits(programs["varying"])
    for name, p in programs.items():
        (OUT / (name + ".json")).write_text(json.dumps(p, indent=1) + "\n")
        Image.fromarray(render(p)).save(OUT / (name + ".png"))
    (OUT / "scores.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("accepted", last, summary["edits"])


if __name__ == "__main__":
    run()
