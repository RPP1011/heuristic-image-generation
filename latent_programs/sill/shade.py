"""Explain the shadow at the far end with a single local change of light."""

import json

import numpy as np
from PIL import Image

from .assess import OUT, evaluation
from .fit import HOLD
from .program import basis, coordinates, falloff, field, render

SIDES = np.r_[192:216, 232:256]
GAP = np.arange(216, 232)


def fit(p, ref):
    y, x = np.meshgrid(np.arange(256) + 0.5, SIDES + 0.5, indexing="ij")
    axis = p["axis"]
    _, d = coordinates(axis, x, y)
    tied = ["lit_top", "lip"]
    w = basis(d, [s["offset_px"] for s in p["section"]])
    select = w @ np.array([s["name"] in tied for s in p["section"]], float)
    dist = y - axis["center_px"][1] - (x - axis["center_px"][0]) * axis["slope"]
    select *= (dist >= -15) & (dist <= 6)
    err = (field(p)[:, SIDES] - ref).mean(2)
    # Columnwise normal equations for the shared illumination drop.
    v = (select * err).sum(0)
    q = (select**2).sum(0)
    start, stop, soft = np.mgrid[192:217, 232:265, 1:17].reshape(3, -1, 1)
    strength = falloff(SIDES + 0.5, start, stop, soft)
    denom = strength**2 @ q
    numer = strength @ v
    drop = np.rint(numer / np.maximum(denom, 1e-8)).clip(0, 115)
    objective = drop**2 * denom - 2 * drop * numer
    k = objective.argmin()
    cx = axis["center_px"][0]
    return {
        **p,
        "shade": {
            "on": tied,
            "interval_px": [int(start[k, 0]) - cx, int(stop[k, 0]) - cx],
            "transition_px": int(soft[k, 0]),
            "drop": int(drop[k]),
        },
    }


def run():
    reference = np.asarray(Image.open("run/one_to_one/reference.png"))
    initial = json.loads((OUT / "varying.json").read_text())
    a = {**initial["axis"], "width_change": 0}
    after = fit(initial, reference[:, SIDES])
    first = render(initial)
    final = render(after)
    assert np.array_equal(first[:, :192], final[:, :192])
    result = {"changed_left_of_192": 0}
    for name, ix in [
        ("ends", SIDES),
        ("gap", GAP),
        ("previous_gap", HOLD),
        ("extension", np.arange(200, 256)),
    ]:
        before = evaluation(reference, first, a, ix)
        change = evaluation(reference, final, a, ix)
        result[name] = {"plain": before, "shadow": change}
        print(
            name,
            *(
                round(v, 2)
                for v in [
                    before["rgb_mae"],
                    change["rgb_mae"],
                    before["edge_mae_px"],
                    change["edge_mae_px"],
                ]
            ),
        )
    g = result["gap"]
    result["passed"] = (
        g["shadow"]["rgb_mae"] < g["plain"]["rgb_mae"]
        and g["shadow"]["edge_mae_px"] <= g["plain"]["edge_mae_px"] + 0.5
    )
    print(after["shade"], result["passed"])
    Image.fromarray(final).save(OUT / "shade.png")
    (OUT / "shade.json").write_text(json.dumps(after, indent=1) + "\n")
    (OUT / "shade-scores.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run()
